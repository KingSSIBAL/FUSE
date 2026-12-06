"""Streaming DuckDB export to Excel (.xlsx), CSV/TSV, Parquet, GUILD lineage, and job runner."""

from __future__ import annotations

import json
import math
import ntpath
import os
import re
import uuid
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sqlalchemy import select, text
from sqlglot import exp

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _clusters_uid_sql, _configured_source_canon_map, _qualify_uid_sql
from fused_engine.cluster.runner import resolve_clusters_uid_col
from fused_engine.ingest import _WIN_DEV_RE, ensure_excel_extension
from fused_engine.schemas.project_config import SurvivorshipConfig
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import Synonym, resolve_model_version, version_variants
from fused_engine.storage.store import find_scored_source_for_con

if TYPE_CHECKING:
    from collections.abc import Sequence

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


def sanitize_sheet_name(name: str) -> str:
    return _BAD_SHEET_RE.sub("_", name).strip("'")[:31].strip("'") or "Sheet"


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


_SCALAR_STR_RE = re.compile(r"(?:N?VAR)?CHAR(?:\(\d+\))?|BPCHAR|TEXT|STRING")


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


def _confine_export_path(raw_target: Path, allowed_root: str) -> str:
    resolved = os.path.normpath(os.path.realpath(raw_target))
    prefix = allowed_root if allowed_root.endswith(os.sep) else allowed_root + os.sep
    if not resolved.startswith(prefix) and os.path.normcase(resolved).startswith(os.path.normcase(prefix)):
        resolved = allowed_root + resolved[len(allowed_root) :]
    if not resolved.startswith(prefix):
        raise ValueError("Export destination must remain inside the project exports/ directory.")
    return resolved


def _resolve_local_export_abs(dest: Path) -> Path:
    return su.resolve_local_abs_path(dest, subject="Export destination")


def _is_within_dir(target_real: str, root_real: str, *, strict_inside: bool = False) -> bool:
    t_norm, r_norm = os.path.normcase(target_real), os.path.normcase(root_real)
    if not strict_inside and t_norm == r_norm:
        return True
    prefix = r_norm if r_norm.endswith(os.sep) else r_norm + os.sep
    return t_norm.startswith(prefix)


def _check_export_traversal(raw: str, dest: Path) -> None:
    if su.is_unc_or_device_path(raw):
        raise ValueError("Destination path cannot use UNC or Windows device prefixes.")
    win_p = PureWindowsPath(raw)
    has_rel_drive = (bool(dest.drive) and not dest.is_absolute()) or (bool(win_p.drive) and not win_p.is_absolute())
    if ".." in dest.parts or ".." in win_p.parts or has_rel_drive:
        raise ValueError("Destination path cannot contain '..' traversal or drive-relative segments.")


def _validate_export_parts(raw: str, dest: Path, allowed_suffixes: tuple[str, ...]) -> None:
    leaf = dest.name
    if not leaf or leaf in (".", "..") or _BAD_FILE_RE.search(leaf):
        raise ValueError(f"Invalid export filename: {leaf!r}")
    non_anchors = [pt for pt in dest.parts if pt not in (dest.anchor, os.sep, "/")]
    if any(_BAD_EXPORT_PART_RE.search(pt) for pt in non_anchors):
        raise ValueError(f"Destination path contains invalid characters: {raw}")
    if any(_WIN_DEV_RE.match(pt) for pt in non_anchors):
        raise ValueError(f"Reserved Windows device name is not allowed: {raw}")
    if allowed_suffixes and dest.suffix.lower() not in {sx.lower() for sx in allowed_suffixes}:
        raise ValueError(f"Destination path '{raw}' must end with {' or '.join(allowed_suffixes)}.")


def _resolve_disk_store_export(raw: str, dest: Path, store: Any) -> Path:
    proj_root = os.path.normpath(os.path.realpath(store.project_dir))
    exp_root = os.path.normpath(os.path.realpath(Path(proj_root) / "exports"))
    if dest.is_absolute() or (os.name == "nt" and ntpath.isabs(raw)):
        resolved = _resolve_local_export_abs(dest)
        if _is_within_dir(str(resolved), proj_root) and not _is_within_dir(str(resolved), exp_root, strict_inside=True):
            raise ValueError("In-project exports must be saved inside the project exports/ directory.")
        return resolved
    rel_sub = Path(*dest.parts[1:]) if len(dest.parts) > 1 and dest.parts[0].lower() == "exports" else dest
    return Path(_confine_export_path(Path(exp_root) / rel_sub, exp_root))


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
    if _WIN_DEV_RE.match(resolved.name):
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
    if fmt == "xlsx" and not skip_excel_count_check:
        cnt_row = cur.execute(f"SELECT COUNT(*) FROM {esc_t}{w_sql}").fetchone()  # noqa: S608
        n = int((cnt_row or [0])[0] or 0)
        if n > EXCEL_MAX_DATA_ROWS:
            raise ValueError(f"EXCEL_ROW_LIMIT_EXCEEDED: {n:,} > {EXCEL_MAX_DATA_ROWS:,}")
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
        ensure_excel_extension(cur)
    part = dest.with_name(f"{dest.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        cur.execute(f"COPY ({sql}) TO {su.sql_str(part.as_posix())} ({opts})")
        su.replace_atomic(part, dest)
    except Exception:
        with suppress(Exception):
            part.unlink(missing_ok=True)
        raise
    if store is not None:
        write_guild_lineage_json(
            dest, store=store, metadata={"export_format": fmt, **(lineage_metadata or {})}, model_version=model_version
        )
    return dest


def _run_export(dest_in: P, fmt: str, opts: str, **kw: Any) -> Path:
    con = kw.get("con")
    store = kw.get("store")
    if con is None and store is None:
        raise ValueError(f"Either store or con must be provided for export ({fmt})")
    tbl = str(kw.get("table_name", "clusters"))
    where = kw.get("where_clause")
    cur, owns = (con, False) if con is not None else (store.get_duckdb_cursor(), True)  # type: ignore[union-attr]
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
        return _write_atomic_export(
            cur,
            sql,
            dest,
            fmt,
            opts,
            store,
            model_version=kw.get("model_version"),
            lineage_metadata=kw.get("lineage_metadata"),
        )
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


def _resolve_versioned_export_table(cur: Any, prefix: str, default_table: str, raw_mv: Any) -> str:
    if not raw_mv:
        return default_table
    cands = [f"{prefix}_{v}" for v in version_variants(str(raw_mv))]
    if hit := next((t for t in cands if su.table_exists(cur, t)), None):
        return hit
    raise ValueError(f"No {prefix} table found for model_version {raw_mv!r} (checked: {', '.join(cands)})")


def _save_export_resolved_path(store: Any, job_id: str, resolved_path: Path) -> None:
    if not job_id or not hasattr(store, "get_sqlite_session"):
        return
    from fused_engine.storage.models import Job

    @with_db_retry()
    def _persist() -> None:
        with store.get_sqlite_session() as sess:
            if (job_obj := sess.get(Job, job_id)) is not None:
                job_obj.params_json = {**(job_obj.params_json or {}), "resolved_path": str(resolved_path)}
                sess.add(job_obj)
                sess.commit()

    _persist()


def _resolve_target_export_table(
    cur: Any, store: Any, p: Mapping[str, Any]
) -> tuple[str, str | None, dict[str, Any], dict[str, Any] | None]:
    exp_type, raw_mv = p.get("export_type"), p.get("model_version")
    if exp_type == "golden_records":
        tmp_tbl, meta = _materialize_golden_records_temp(
            cur, store, raw_mv, p.get("include_conflict_audit"), p.get("columns")
        )
        return tmp_tbl, tmp_tbl, meta, None
    if exp_type == "posterior_mi":
        raw_m = p.get("mi_imputations")
        tmp_tbl, pooled, meta = _materialize_posterior_mi_temp(cur, store, raw_mv, 20 if raw_m is None else int(raw_m))
        return tmp_tbl, tmp_tbl, meta, pooled
    if p.get("table_name"):
        target_table = str(p["table_name"])
    elif exp_type == "labels":
        target_table = "labels"
    elif exp_type == "pairs":
        target_table = _resolve_versioned_export_table(cur, "scored", "scored_pairs", raw_mv)
    elif exp_type in (None, "clusters", "excel"):
        target_table = _resolve_versioned_export_table(cur, "clusters", "clusters", raw_mv)
    else:
        target_table = str(exp_type)
    return su.resolve_active_clusters_table(cur, target_table) or target_table, None, {}, None


def _dispatch_export_format(fmt: str, exp_type: Any, base_kw: dict[str, Any], p: Mapping[str, Any]) -> Path:
    default_san = True
    if fmt in ("excel", "xlsx") or str(exp_type or "").lower() == "excel":
        return export_to_excel(**base_kw, sanitize_formulas=bool(p.get("sanitize_formulas", default_san)))
    if fmt in ("csv", "tsv"):
        return export_to_csv(
            **base_kw,
            sanitize_formulas=bool(p.get("sanitize_formulas", default_san)),
            delimiter="\t" if fmt == "tsv" else ",",
        )
    if fmt == "parquet":
        san_pq = bool(p.get("sanitize_formulas", exp_type in ("golden_records", "posterior_mi")))
        return export_to_parquet(**base_kw, sanitize_formulas=san_pq)
    raise ValueError(f"Unsupported export format: {p.get('format')}")


def run_export_job(ctx: Any) -> Path:
    store, p = ctx.store, ctx.params
    exp_type, raw_mv = p.get("export_type"), p.get("model_version")
    ctx.report_progress(0, 100)
    cur = ctx.get_duckdb_cursor()
    tmp_tbl: str | None = None
    try:
        dest = resolve_export_destination(p["destination_path"], store)
        fmt = str(p.get("format") or "parquet").lower()
        actual_table, tmp_tbl, lineage_meta, rubin_pooled = _resolve_target_export_table(cur, store, p)
        ctx.report_progress(30, 100)
        base_kw: dict[str, Any] = {
            "destination_path": dest,
            "store": store,
            "con": cur,
            "table_name": actual_table,
            "columns": None if exp_type in ("golden_records", "posterior_mi") else p.get("columns"),
            "where_clause": p.get("where_clause"),
            "skip_excel_count_check": bool(p.get("_excel_count_checked", False)),
            "model_version": raw_mv,
            "prevalidated_dest": True,
            "lineage_metadata": lineage_meta or None,
        }
        out = _dispatch_export_format(fmt, exp_type, base_kw, p)
        if rubin_pooled is not None:
            _write_rubin_pooled_sidecar(out, rubin_pooled)
        _save_export_resolved_path(store, str(getattr(ctx, "job_id", "") or ""), out)
        with suppress(Exception):
            store.mark_stage_done("export")
        ctx.report_progress(100, 100)
        return out
    finally:
        if tmp_tbl is not None:
            with suppress(Exception):
                su.drop_rel(cur, tmp_tbl)
        with suppress(Exception):
            cur.close()


def _scored_source_has_multiple_datasets(con: Any, scored_src: str | None) -> bool:
    if not scored_src:
        return False
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    if is_tbl and not su.table_exists(con, scored_src):
        return False
    sp_cols = {c.lower() for c in su.describe_cols(con, scored_src, is_table=is_tbl)}
    if not ({"source_dataset_l", "source_dataset_r"} <= sp_cols):
        return False
    sl_c = "LOWER(regexp_replace(TRIM(CAST(source_dataset_l AS VARCHAR)), '^(norm_|src_)', '', 'i'))"
    sr_c = "LOWER(regexp_replace(TRIM(CAST(source_dataset_r AS VARCHAR)), '^(norm_|src_)', '', 'i'))"
    if con.execute(f"SELECT 1 FROM {scored_src} WHERE {sl_c} != {sr_c} LIMIT 1").fetchone() is not None:  # noqa: S608
        return True
    return (
        con.execute(
            f"SELECT 1 FROM {scored_src} WHERE {sl_c} != (SELECT {sl_c} FROM {scored_src} LIMIT 1) LIMIT 1"  # noqa: S608
        ).fetchone()
        is not None
    )


def is_multisource_clusters(
    con: Any, clusters_tbl: str, cfg: Mapping[str, Any] | None, *, scored_src: str | None = '"scored_pairs"'
) -> bool:
    if "source_dataset" in {c.lower() for c in su.describe_cols(con, clusters_tbl)}:
        return True
    eff_cfg = dict(cfg) if cfg else {}
    if sources := (eff_cfg.get("sources") or []):
        return su.resolve_link_type(eff_cfg, len(sources)) != "dedupe_only"
    if eff_cfg and su.normalize_link_mode(eff_cfg.get("link_mode")) in ("dedupe", "dedupe_only"):
        return False
    return _scored_source_has_multiple_datasets(con, scored_src)


def scored_pair_info(
    con: Any,
    use_composite: bool,
    *,
    scored_src: str | None = '"scored_pairs"',
    preferred_uid: str | None = None,
    source_canon_map: Mapping[str, str] | None = None,
) -> tuple[list[str], str, str, str] | None:
    if not scored_src:
        return None
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    if is_tbl and not su.table_exists(con, scored_src):
        return None
    p_cols = su.describe_cols(con, scored_src, is_table=is_tbl)
    lmap = {c.lower(): c for c in p_cols}
    uid_l = su.resolve_pair_id_col(p_cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    uid_r = su.resolve_pair_id_col(p_cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    ql, qr = f"s.{su.escape_identifier(uid_l)}", f"s.{su.escape_identifier(uid_r)}"
    if use_composite and "source_dataset_l" in lmap and "source_dataset_r" in lmap:
        sl, sr = (
            f"s.{su.escape_identifier(lmap['source_dataset_l'])}",
            f"s.{su.escape_identifier(lmap['source_dataset_r'])}",
        )
        return (
            p_cols,
            scored_src,
            _qualify_uid_sql(ql, sl, source_canon_map, lower_pfx=True),
            _qualify_uid_sql(qr, sr, source_canon_map, lower_pfx=True),
        )
    return p_cols, scored_src, f"CAST({ql} AS VARCHAR)", f"CAST({qr} AS VARCHAR)"


def intra_cluster_weights_cte_sql(sp_info: tuple[list[str], str, str, str], threshold_sql: str) -> str:
    _, sp_ref, sp_l, sp_r = sp_info
    return (
        f"intra_edges AS (SELECT m1.cluster_id, LEAST({sp_l}, {sp_r}) AS u_a, GREATEST({sp_l}, {sp_r}) AS u_b, MAX(COALESCE(s.match_weight, 0.0))::DOUBLE AS edge_weight "  # noqa: S608
        f"FROM {sp_ref} s JOIN members m1 ON {sp_l} = m1.uid JOIN members m2 ON {sp_r} = m2.uid AND m1.cluster_id = m2.cluster_id "
        f"WHERE COALESCE(s.match_weight, 0.0) >= {threshold_sql} AND {sp_l} != {sp_r} GROUP BY 1, 2, 3), "
        f"edge_counts AS (SELECT cluster_id, COUNT(*)::DOUBLE AS edge_cnt, ROUND(MIN(edge_weight), 4)::DOUBLE AS min_weight, ROUND(MAX(edge_weight), 4)::DOUBLE AS max_weight, ROUND(AVG(edge_weight), 4)::DOUBLE AS mean_weight FROM intra_edges GROUP BY cluster_id)"
    )


@with_db_retry()
def _lookup_export_model_threshold(store: Any, target_mv: str, req_mv: str | None) -> tuple[str | None, float]:
    with store.get_sqlite_session() as s:
        mv = resolve_model_version(s, target_mv) if target_mv else None
        if mv is None and not req_mv:
            mv = resolve_model_version(s, None, fallback_active=True)
        if mv is not None:
            return mv.version, float(mv.threshold_weight)
    return None, 0.0


def _resolve_export_clusters_table(con: Any, raw_mv: str | None) -> str | None:
    if raw_mv:
        cands = [f"clusters_{v}" for v in version_variants(raw_mv)]
        return next((t for t in cands if su.SAFE_IDENTIFIER_REGEX.match(t) and su.table_exists(con, t)), None)
    return su.resolve_active_clusters_table(con)


def _create_weighted_clusters_export_view(con: Any, store: Any, tbl: str, raw_mv: str | None) -> str | None:
    cl_cols = su.describe_cols(con, tbl)
    if {"min_weight", "max_weight", "mean_weight"} <= {c.lower() for c in cl_cols}:
        return None
    cfg = store.read_config() if store is not None else {}
    req_mv = raw_mv.strip() or None if isinstance(raw_mv, str) else None
    target_mv = req_mv or str(cfg.get("active_model_version") or "").strip()
    found_ver, threshold = (
        _lookup_export_model_threshold(store, target_mv, req_mv) if store is not None else (None, 0.0)
    )
    scored_src = find_scored_source_for_con(con, store, found_ver or req_mv, fallback_any=req_mv is None)
    q_tbl = su.escape_identifier(tbl)
    c_uid_col = resolve_clusters_uid_col(con, tbl, cfg)
    use_comp = is_multisource_clusters(con, tbl, cfg, scored_src=scored_src)
    src_canon_map = _configured_source_canon_map(cfg) if use_comp else None
    sp_info = scored_pair_info(
        con,
        use_comp,
        scored_src=scored_src,
        preferred_uid=su.preferred_uid_from_cfg(cfg) or c_uid_col,
        source_canon_map=src_canon_map,
    )
    proj_cols = ", ".join(f"c.{su.escape_identifier(c)}" for c in cl_cols)
    view_name = f"_fused_exp_clusters_{uuid.uuid4().hex[:8]}"
    q_view = su.escape_identifier(view_name)
    if sp_info is None:
        con.execute(
            f"CREATE OR REPLACE VIEW {q_view} AS SELECT {proj_cols}, NULL::DOUBLE AS min_weight, NULL::DOUBLE AS max_weight, NULL::DOUBLE AS mean_weight FROM {q_tbl} c"  # noqa: S608
        )
        return view_name
    m_uid = _clusters_uid_sql(
        {c.lower() for c in cl_cols},
        alias="c",
        is_ms=use_comp,
        source_canon_map=src_canon_map,
        lower_pfx=True,
        uid_col=c_uid_col,
    )
    sizes_cte = f"cluster_sizes AS (SELECT CAST(cluster_id AS VARCHAR) AS cluster_id, COUNT(*)::INT AS size FROM {q_tbl} GROUP BY cluster_id)"  # noqa: S608
    members_cte = f"members AS (SELECT CAST(c.cluster_id AS VARCHAR) AS cluster_id, {m_uid} AS uid FROM {q_tbl} c JOIN cluster_sizes cs ON CAST(c.cluster_id AS VARCHAR) = cs.cluster_id WHERE cs.size > 1)"  # noqa: S608
    weights_cte = intra_cluster_weights_cte_sql(sp_info, repr(float(threshold)))
    con.execute(
        f"CREATE OR REPLACE VIEW {q_view} AS WITH {sizes_cte}, {members_cte}, {weights_cte} "  # noqa: S608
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
        su.validate_where_clause(str(where))
    w_sql = f" WHERE {where}" if where else ""
    cnt_row = con.execute(f"SELECT COUNT(*) FROM {su.escape_identifier(tbl)}{w_sql}").fetchone()  # noqa: S608
    if (n := int((cnt_row or [0])[0] or 0)) > EXCEL_MAX_DATA_ROWS:
        raise ValueError(f"EXCEL_ROW_LIMIT_EXCEEDED: {n:,} > {EXCEL_MAX_DATA_ROWS:,}")
    return True


_WEIGHT_COLS = frozenset({"min_weight", "max_weight", "mean_weight"})


def _where_uses_weight_cols(where: Any) -> bool:
    if not where:
        return False
    low = str(where).lower()
    return any(col in low for col in _WEIGHT_COLS)


def _prepare_clusters_export_view(
    con: Any, store: Any, orig_params: Mapping[str, Any], raw_mv: str | None
) -> tuple[str | None, bool]:
    tbl = _resolve_export_clusters_table(con, raw_mv)
    if tbl is None:
        return None, False
    needs_weight_where = _where_uses_weight_cols(orig_params.get("where_clause"))
    excel_checked = False
    if not needs_weight_where:
        excel_checked = _check_excel_cluster_row_limit(con, tbl, orig_params)
    view_name = _create_weighted_clusters_export_view(con, store, tbl, raw_mv)
    if needs_weight_where:
        excel_checked = _check_excel_cluster_row_limit(con, view_name or tbl, orig_params)
    return view_name, excel_checked


def execute_clusters_export_job(ctx: Any) -> Path:
    view_name: str | None = None
    orig_params = dict(ctx.params or {})
    if orig_params.get("export_type") in ("golden_records", "posterior_mi"):
        return run_export_job(ctx)
    raw_mv = str(orig_params["model_version"]) if orig_params.get("model_version") else None
    excel_checked = False
    try:
        con = ctx.get_duckdb_cursor()
        try:
            view_name, excel_checked = _prepare_clusters_export_view(con, ctx.store, orig_params, raw_mv)
        finally:
            with suppress(Exception):
                con.close()
        if view_name is not None or excel_checked:
            ctx.params = {
                **orig_params,
                **({"table_name": view_name} if view_name is not None else {}),
                **({"_excel_count_checked": True} if excel_checked else {}),
            }
        return run_export_job(ctx)
    finally:
        ctx.params = orig_params
        if view_name is not None:
            dcon = ctx.store.get_duckdb_cursor()
            try:
                su.drop_rel(dcon, view_name)
            finally:
                with suppress(Exception):
                    dcon.close()


def _canon_tie_key(val: Any) -> str:
    return "" if val is None else json.dumps(val, sort_keys=True, separators=(",", ":"), default=str)


def _freeze_hashable(val: Any) -> Any:
    if isinstance(val, list):
        return ("__list__", tuple(_freeze_hashable(x) for x in val))
    if isinstance(val, tuple):
        return ("__tuple__", tuple(_freeze_hashable(x) for x in val))
    if isinstance(val, Mapping):
        items = sorted(
            ((_canon_tie_key(k), _freeze_hashable(k), _freeze_hashable(v)) for k, v in val.items()), key=lambda t: t[0]
        )
        return ("__dict__", tuple((fk, fv) for _, fk, fv in items))
    if isinstance(val, (set, frozenset)):
        items_s = sorted(((_canon_tie_key(x), _freeze_hashable(x)) for x in val), key=lambda t: t[0])
        return ("__set__", tuple(fx for _, fx in items_s))
    return bytes(val) if isinstance(val, bytearray) else val


def _column_value_counts(
    records: Sequence[Mapping[str, Any]], columns: Sequence[str]
) -> tuple[dict[str, Counter[Any]], dict[str, dict[Any, Any]]]:
    counts: dict[str, Counter[Any]] = {c: Counter() for c in columns}
    orig_vals: dict[str, dict[Any, Any]] = {c: {} for c in columns}
    for rec in records:
        for c in columns:
            if (val := rec.get(c)) is not None:
                fk = _freeze_hashable(val)
                counts[c][fk] += 1
                orig_vals[c].setdefault(fk, val)
    return counts, orig_vals


def _select_medoid(
    records: Sequence[Mapping[str, Any]], columns: Sequence[str], counts: Mapping[str, Counter[Any]]
) -> dict[str, Any]:
    def _rank(rec: Mapping[str, Any]) -> tuple[int, int, tuple[int, ...], tuple[str, ...]]:
        agree = 0
        non_null = 0
        support: list[int] = []
        for c in columns:
            if (val := rec.get(c)) is not None:
                cnt = counts[c][_freeze_hashable(val)]
                agree += cnt - 1
                non_null += 1
                support.append(-cnt)
            else:
                support.append(0)
        return -agree, -non_null, tuple(support), tuple(_canon_tie_key(rec.get(c)) for c in columns)

    best = min(records, key=_rank)
    return {c: best.get(c) for c in columns}


def _pick_best_fd_tuple(
    medoid_tuple: tuple[Any, ...],
    medoid_frozen: tuple[Any, ...],
    columns: Sequence[str],
    counts: Mapping[str, Counter[Any]],
    valid_fd_tuples: Sequence[tuple[Any, ...]],
) -> dict[str, Any]:
    if not valid_fd_tuples:
        raise ValueError("valid_fd_tuples must not be empty when medoid requires repair.")

    def _rank_fd(cand: tuple[Any, ...]) -> tuple[int, tuple[str, ...]]:
        prod = 1
        agreements = 0
        for i, c in enumerate(columns):
            fk = _freeze_hashable(cand[i])
            prod *= counts[c].get(fk, 0) + 1
            if medoid_tuple[i] is not None and medoid_frozen[i] == fk:
                agreements += 1
        return -(prod << agreements), tuple(_canon_tie_key(v) for v in cand)

    best_tuple = min(valid_fd_tuples, key=_rank_fd)
    return dict(zip(columns, best_tuple, strict=True))


def _fill_medoid_nulls(
    medoid: dict[str, Any],
    columns: Sequence[str],
    counts: Mapping[str, Counter[Any]],
    orig_vals: Mapping[str, Mapping[Any, Any]],
) -> dict[str, Any]:
    for c in columns:
        if medoid[c] is None and counts[c]:
            best_fk = min(counts[c], key=lambda fk: (-counts[c][fk], _canon_tie_key(orig_vals[c][fk])))
            medoid[c] = orig_vals[c][best_fk]
    return medoid


def resolve_golden_record_fd_mpd(
    records: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    valid_fd_tuples: Sequence[tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """Resolve a cluster golden record via medoid anchoring and exact Unary-FD MPD survivorship."""
    if not records:
        raise ValueError("records must not be empty.")
    if not columns:
        return {}
    counts, orig_vals = _column_value_counts(records, columns)
    medoid = _select_medoid(records, columns, counts)
    if valid_fd_tuples is None:
        return _fill_medoid_nulls(medoid, columns, counts, orig_vals)
    n_cols = len(columns)
    for cand in valid_fd_tuples:
        if len(cand) != n_cols:
            raise ValueError(f"FD tuple length {len(cand)} does not match columns length {n_cols}.")
    medoid_tuple = tuple(medoid[c] for c in columns)
    medoid_frozen = tuple(_freeze_hashable(v) for v in medoid_tuple)
    if None not in medoid_tuple and medoid_frozen in {tuple(_freeze_hashable(v) for v in t) for t in valid_fd_tuples}:
        return medoid
    return _pick_best_fd_tuple(medoid_tuple, medoid_frozen, columns, counts, valid_fd_tuples)


def _validate_rubin_inputs(estimates: Sequence[float], within_variances: Sequence[float]) -> int:
    m = len(estimates)
    if m < 2:
        raise ValueError("At least 2 imputations are required for Rubin's Rules pooling.")
    if len(within_variances) != m:
        raise ValueError(f"estimates ({m}) and within_variances ({len(within_variances)}) must have equal length.")
    if any(not math.isfinite(q) for q in estimates):
        raise ValueError("estimates must contain only finite numbers.")
    if any(not math.isfinite(u) or u < 0.0 for u in within_variances):
        raise ValueError("within_variances must contain only finite non-negative numbers.")
    return m


def pool_rubin_rules(estimates: Sequence[float], within_variances: Sequence[float]) -> dict[str, float | None]:
    """Pool M multiply-imputed estimates and within-imputation variances via Rubin's Rules."""
    m = _validate_rubin_inputs(estimates, within_variances)
    q_bar = sum(estimates) / m
    u_bar = sum(within_variances) / m
    b_var = sum((q - q_bar) ** 2 for q in estimates) / (m - 1)
    between_component = (1.0 + 1.0 / m) * b_var
    t_var = u_bar + between_component
    se = math.sqrt(t_var)
    df: float | None = None
    if b_var > 0.0:
        with suppress(OverflowError):
            cand = (m - 1) * (t_var / between_component) ** 2
            if math.isfinite(cand):
                df = cand
    return {"q_bar": q_bar, "u_bar": u_bar, "b_var": b_var, "t_var": t_var, "se": se, "df": df}


_SURVIVORSHIP_META_COLS = frozenset(
    {"cluster_id", "unique_id", "source_dataset", "min_weight", "max_weight", "mean_weight"}
)
_GOLDEN_CHUNK_CLUSTERS = 1_000


def _survivorship_meta_cols(uid_col: str | None = None) -> frozenset[str]:
    return _SURVIVORSHIP_META_COLS | {uid_col.lower()} if uid_col else _SURVIVORSHIP_META_COLS


class _FDGroupIndex:
    """Pre-indexed FD tuples for O(1) clean-medoid lookup and O(cluster_hits) repair."""

    __slots__ = ("by_col_val", "global_min", "n_cols", "tuples", "valid_frozen")

    def __init__(
        self, tuples: Sequence[tuple[Any, ...]], n_cols: int, global_min: tuple[Any, ...] | None = None
    ) -> None:
        self.n_cols = n_cols
        self.tuples = tuple(tuples)
        self.valid_frozen: set[tuple[Any, ...]] = set()
        self.by_col_val: tuple[dict[Any, list[int]], ...] = tuple({} for _ in range(n_cols))
        for idx, cand in enumerate(self.tuples):
            frozen = tuple(_freeze_hashable(v) for v in cand)
            self.valid_frozen.add(frozen)
            for col_i, fk in enumerate(frozen):
                self.by_col_val[col_i].setdefault(fk, []).append(idx)
        self.global_min = (
            global_min
            if global_min is not None
            else (min(self.tuples, key=lambda t: tuple(_canon_tie_key(v) for v in t)) if self.tuples else None)
        )


def _resolve_fd_group_indexed(
    records: Sequence[Mapping[str, Any]], columns: Sequence[str], fd_index: _FDGroupIndex
) -> dict[str, Any]:
    counts, _ = _column_value_counts(records, columns)
    medoid = _select_medoid(records, columns, counts)
    medoid_tuple = tuple(medoid[c] for c in columns)
    medoid_frozen = tuple(_freeze_hashable(v) for v in medoid_tuple)
    if None not in medoid_tuple and medoid_frozen in fd_index.valid_frozen:
        return medoid
    hit_indices: set[int] = set()
    for col_i, col in enumerate(columns):
        col_map = fd_index.by_col_val[col_i]
        for fk in counts[col]:
            if idxs := col_map.get(fk):
                hit_indices.update(idxs)
    if not hit_indices:
        if fd_index.global_min is None:
            raise ValueError("valid_fd_tuples must not be empty when medoid requires repair.")
        return dict(zip(columns, fd_index.global_min, strict=True))
    return _pick_best_fd_tuple(medoid_tuple, medoid_frozen, columns, counts, [fd_index.tuples[i] for i in hit_indices])


def parse_survivorship_config(cfg: Mapping[str, Any] | None) -> SurvivorshipConfig:
    raw = (cfg or {}).get("survivorship")
    if isinstance(raw, SurvivorshipConfig):
        return raw
    if isinstance(raw, Mapping):
        return SurvivorshipConfig.model_validate(dict(raw))
    return SurvivorshipConfig()


def _resolve_source_priority_value(
    records: Sequence[Mapping[str, Any]], col: str, priority: Sequence[str], fallback: Any
) -> Any:
    rank_map = {s.strip().lower(): i for i, s in enumerate(priority)}
    ranked = [
        (rank_map.get(str(r.get("source_dataset") or "").strip().lower(), len(rank_map)), r.get(col))
        for r in records
        if r.get(col) is not None
    ]
    return min(ranked, key=lambda t: (t[0], _canon_tie_key(t[1])))[1] if ranked else fallback


def _resolve_column_strategy_value(
    records: Sequence[Mapping[str, Any]], col: str, strategy: str, priority: Sequence[str], medoid_val: Any
) -> Any:
    if strategy in ("medoid", "fd_mpd"):
        return medoid_val
    if strategy == "source_priority":
        return _resolve_source_priority_value(records, col, priority, medoid_val)
    non_null = [r.get(col) for r in records if r.get(col) is not None]
    if not non_null:
        return None
    if strategy == "most_frequent":
        cnts, origs = _column_value_counts(records, (col,))
        best_fk = min(cnts[col], key=lambda fk: (-cnts[col][fk], _canon_tie_key(origs[col][fk])))
        return origs[col][best_fk]
    if strategy == "most_complete":
        return min(non_null, key=lambda v: (-len(str(v)), _canon_tie_key(v)))
    return non_null[-1]


def _fd_canon_order_sql(g_cols: Sequence[str], alias: str = "") -> str:
    pfx = f"{alias}." if alias else ""
    return ", ".join(f"CAST(to_json({pfx}{su.escape_identifier(c)}) AS VARCHAR)" for c in g_cols)


@contextmanager
def _fd_temp_tables(cur: Any, tbl: str, fd_groups: Sequence[Sequence[str]], attr_set: frozenset[str]) -> Any:
    created: dict[tuple[str, ...], tuple[str, tuple[Any, ...]]] = {}
    q_tbl = su.escape_identifier(tbl)
    try:
        for grp in fd_groups:
            g_cols = tuple(c for c in grp if c in attr_set)
            if len(g_cols) < 2 or g_cols in created:
                continue
            q_cols = ", ".join(su.escape_identifier(c) for c in g_cols)
            not_null = " AND ".join(f"{su.escape_identifier(c)} IS NOT NULL" for c in g_cols)
            order_sql = _fd_canon_order_sql(g_cols)
            fd_tbl = f"_fuse_fd_{uuid.uuid4().hex[:8]}"
            q_fd = su.escape_identifier(fd_tbl)
            cur.execute(
                f"CREATE OR REPLACE TEMP TABLE {q_fd} AS "  # noqa: S608
                f"SELECT {q_cols} FROM ("
                f"SELECT {q_cols}, COUNT(*)::BIGINT AS __fd_cnt FROM {q_tbl} WHERE {not_null} GROUP BY {q_cols}"
                f") QUALIFY ROW_NUMBER() OVER (PARTITION BY {su.escape_identifier(g_cols[0])} ORDER BY __fd_cnt DESC, {order_sql}) = 1"
            )
            if (
                min_row := cur.execute(f"SELECT {q_cols} FROM {q_fd} ORDER BY {order_sql} LIMIT 1").fetchone()  # noqa: S608
            ) is not None:
                created[g_cols] = (fd_tbl, tuple(min_row))
            else:
                su.drop_rel(cur, fd_tbl)
        yield created
    finally:
        for fd_tbl, _ in created.values():
            with suppress(Exception):
                su.drop_rel(cur, fd_tbl)


def _load_batch_fd_indices(
    cur: Any, fd_tables: Mapping[tuple[str, ...], tuple[str, tuple[Any, ...]]], batch_tbl: str, batch_where: str
) -> dict[tuple[str, ...], _FDGroupIndex]:
    if not fd_tables:
        return {}
    indices: dict[tuple[str, ...], _FDGroupIndex] = {}
    q_batch = su.escape_identifier(batch_tbl)
    for g_cols, (fd_tbl, global_min) in fd_tables.items():
        q_fd = su.escape_identifier(fd_tbl)
        q_cols = ", ".join(su.escape_identifier(c) for c in g_cols)
        f_cols = ", ".join(f"f.{su.escape_identifier(c)}" for c in g_cols)
        f_order = _fd_canon_order_sql(g_cols, alias="f")
        qc0 = su.escape_identifier(g_cols[0])
        dep_qcs = [su.escape_identifier(c) for c in g_cols[1:]]
        val_ctes = [
            f"v{i} AS (SELECT DISTINCT {qc} FROM b WHERE {qc} IS NOT NULL)"  # noqa: S608
            for i, qc in enumerate(dep_qcs, start=1)
        ]
        joins = " ".join(f"LEFT JOIN v{i} s{i} ON f.{qc} = s{i}.{qc}" for i, qc in enumerate(dep_qcs, start=1))
        not_null = " OR ".join(f"s{i}.{qc} IS NOT NULL" for i, qc in enumerate(dep_qcs, start=1))
        part_by = ", ".join(f"s{i}.{qc}" for i, qc in enumerate(dep_qcs, start=1))
        ctes = [
            f"b AS (SELECT {q_cols} FROM {q_batch} WHERE {batch_where})",  # noqa: S608
            *val_ctes,
            f"q0 AS (SELECT {f_cols} FROM {q_fd} f SEMI JOIN (SELECT DISTINCT {qc0} FROM b WHERE {qc0} IS NOT NULL) s ON f.{qc0} = s.{qc0})",  # noqa: S608
            f"q_dep AS (SELECT {f_cols} FROM {q_fd} f {joins} WHERE {not_null} QUALIFY ROW_NUMBER() OVER (PARTITION BY {part_by} ORDER BY {f_order}) = 1)",  # noqa: S608
        ]
        sql = f"WITH {', '.join(ctes)} SELECT {q_cols} FROM q0 UNION SELECT {q_cols} FROM q_dep"  # noqa: S608
        rows = [tuple(r) for r in cur.execute(sql).fetchall()]
        indices[g_cols] = _FDGroupIndex(rows, len(g_cols), global_min=global_min)
    return indices


def _collect_column_conflicts(
    records: Sequence[Mapping[str, Any]],
    attr_cols: Sequence[str],
    golden: Mapping[str, Any],
    surv_cfg: SurvivorshipConfig,
) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    for col in attr_cols:
        uniq: dict[Any, Any] = {}
        for rec in records:
            if (val := rec.get(col)) is not None:
                uniq.setdefault(_freeze_hashable(val), val)
        if len(uniq) > 1:
            strat = surv_cfg.column_strategies.get(col, surv_cfg.default_strategy)
            cands = sorted(uniq.values(), key=_canon_tie_key)
            conflicts.append({"column": col, "strategy": strat, "chosen": golden.get(col), "candidates": cands})
    return conflicts


def resolve_cluster_golden_record(
    records: Sequence[Mapping[str, Any]],
    attr_cols: Sequence[str],
    surv_cfg: SurvivorshipConfig,
    valid_fd_by_group: Mapping[tuple[str, ...], Sequence[tuple[Any, ...]] | _FDGroupIndex] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not attr_cols:
        return {}, []
    golden = resolve_golden_record_fd_mpd(records, attr_cols, valid_fd_tuples=None)
    for g_cols, fds in (valid_fd_by_group or {}).items():
        if not all(c in golden for c in g_cols):
            continue
        if isinstance(fds, _FDGroupIndex):
            golden.update(_resolve_fd_group_indexed(records, g_cols, fds))
        elif fds:
            golden.update(resolve_golden_record_fd_mpd(records, g_cols, valid_fd_tuples=fds))
    for col in attr_cols:
        strat = surv_cfg.column_strategies.get(col, surv_cfg.default_strategy)
        if strat not in ("medoid", "fd_mpd"):
            golden[col] = _resolve_column_strategy_value(records, col, strat, surv_cfg.source_priority, golden[col])
    return golden, _collect_column_conflicts(records, attr_cols, golden, surv_cfg)


def _deterministic_cluster_order_sql(cols: Sequence[str], uid_col: str = "unique_id") -> str:
    low = {c.lower(): c for c in cols}
    keys = list(dict.fromkeys(("cluster_id", "source_dataset", uid_col.lower(), "unique_id")))
    order_cols = [su.escape_identifier(low[k]) for k in keys if k in low]
    return f" ORDER BY {', '.join(order_cols)}" if order_cols else ""


def _group_cluster_rows(
    cur: Any, tbl: str, cluster_ids: Sequence[str], *, uid_col: str = "unique_id"
) -> tuple[list[str], list[str], dict[str, list[dict[str, Any]]]]:
    cols = su.describe_cols(cur, tbl)
    meta_cols = _survivorship_meta_cols(uid_col)
    attr_cols = [c for c in cols if c.lower() not in meta_cols]
    if not cluster_ids:
        return cols, attr_cols, {}
    q_cols = ", ".join(su.escape_identifier(c) for c in cols)
    order_sql = _deterministic_cluster_order_sql(cols, uid_col=uid_col)
    in_sql = ", ".join(su.sql_str(cid) for cid in cluster_ids)
    raw_rows = cur.execute(
        f"SELECT {q_cols} FROM {su.escape_identifier(tbl)} WHERE CAST(cluster_id AS VARCHAR) IN ({in_sql}){order_sql}"  # noqa: S608
    ).fetchall()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for raw in raw_rows:
        row = dict(zip(cols, raw, strict=True))
        cid = str(row.get("cluster_id") if row.get("cluster_id") is not None else "")
        grouped.setdefault(cid, []).append(row)
    return cols, attr_cols, grouped


def _available_sources_from_cfg_and_table(
    cur: Any, cfg: Mapping[str, Any], tbl: str | None, cols: Sequence[str]
) -> list[str]:
    seen: list[str] = []
    for src in cfg.get("sources") or ():
        if isinstance(src, Mapping) and (name := str(src.get("name") or "").strip()) and name not in seen:
            seen.append(name)
    src_col = next((c for c in cols if c.lower() == "source_dataset"), None)
    if tbl is not None and src_col is not None:
        q_src = su.escape_identifier(src_col)
        for (val,) in cur.execute(
            f"SELECT DISTINCT {q_src} FROM {su.escape_identifier(tbl)} WHERE {q_src} IS NOT NULL ORDER BY 1"  # noqa: S608
        ).fetchall():
            if (ds := str(val).strip()) and ds not in seen:
                seen.append(ds)
    return seen


def _resolve_survivorship_input_tables(cur: Any, cfg: Mapping[str, Any]) -> dict[str, str]:
    input_tables = su.resolve_input_tables(cur, {**cfg, "link_mode": "link_and_dedupe"})
    for s in cfg.get("sources") or ():
        if not isinstance(s, Mapping) or not (sn := str(s.get("name") or "").strip()) or sn in input_tables:
            continue
        raw_t = str(s.get("table") or "").strip()
        if hit := next((c for c in (f"norm_{sn}", f"src_{sn}", raw_t, sn) if c and su.table_exists(cur, c)), None):
            input_tables[sn] = hit
    return input_tables


def _clusters_has_prefixed_uids(
    cur: Any, tbl: str, uid_col: str, input_tables: Mapping[str, str], src_canon_map: Mapping[str, str]
) -> bool:
    if len(input_tables) <= 1:
        return False
    pfxs = sorted(
        {su.canonical_source_name(k.lower()) for k in input_tables} | {v.lower() for v in src_canon_map.values()}
    )
    if not pfxs:
        return False
    in_sql = ", ".join(su.sql_str(p) for p in pfxs)
    q_uid = f"CAST({su.escape_identifier(uid_col)} AS VARCHAR)"
    q_tbl = su.escape_identifier(tbl)
    pfx_sql = f"LOWER(regexp_replace(TRIM(split_part({q_uid}, ':', 1)), '^(?:norm_)?(?:src_)?', '', 'i'))"
    return (
        cur.execute(
            f"SELECT 1 FROM {q_tbl} WHERE strpos({q_uid}, ':') > 0 AND {pfx_sql} IN ({in_sql}) LIMIT 1"  # noqa: S608
        ).fetchone()
        is not None
    )


def _clusters_use_composite_keys(
    cur: Any, tbl: str, cfg: Mapping[str, Any], scored_src: str | None, input_tables: Mapping[str, str], uid_col: str
) -> bool:
    if is_multisource_clusters(cur, tbl, cfg, scored_src=scored_src):
        return True
    if cfg.get("link_mode") is not None and su.normalize_link_mode(cfg.get("link_mode")) in ("dedupe", "dedupe_only"):
        return False
    return _clusters_has_prefixed_uids(cur, tbl, uid_col, input_tables, _configured_source_canon_map(cfg))


def _build_source_enrich_branches(
    cur: Any,
    cfg: Mapping[str, Any],
    input_tables: Mapping[str, str],
    *,
    use_comp: bool,
    src_canon_map: Mapping[str, str],
    meta_cols: frozenset[str] = _SURVIVORSHIP_META_COLS,
) -> tuple[list[str], list[str]]:
    branches: list[str] = []
    all_attrs: list[str] = []
    seen_attrs: set[str] = set()
    for src_name, src_tbl in input_tables.items():
        s_cols = su.describe_cols(cur, src_tbl)
        s_uid = su.resolve_unique_id_col(cur, src_tbl, cfg=cfg, source_name=src_name)
        canon_src = src_canon_map.get(su.canonical_source_name(src_name.lower()), src_name)
        s_key = (
            f"{su.sql_str(canon_src.lower())} || ':' || CAST(s.{su.escape_identifier(s_uid)} AS VARCHAR)"
            if use_comp
            else f"CAST(s.{su.escape_identifier(s_uid)} AS VARCHAR)"
        )
        s_attrs = [
            c for c in s_cols if not c.startswith("__") and c.lower() not in meta_cols and c.lower() != s_uid.lower()
        ]
        for c in s_attrs:
            if c.lower() not in seen_attrs:
                seen_attrs.add(c.lower())
                all_attrs.append(c)
        attr_sql = (", " + ", ".join(f"s.{su.escape_identifier(c)}" for c in s_attrs)) if s_attrs else ""
        branches.append(
            f"SELECT {s_key} AS __fuse_jkey, {su.sql_str(canon_src)} AS __fuse_src_ds{attr_sql} FROM {su.escape_identifier(src_tbl)} s"  # noqa: S608
        )
    return branches, all_attrs


@contextmanager
def _enriched_clusters_relation(cur: Any, store: Any, tbl: str, cfg: Mapping[str, Any], raw_mv: Any = None) -> Any:
    raw_cols = su.describe_cols(cur, tbl)
    uid_col = resolve_clusters_uid_col(cur, tbl, cfg)
    meta_cols = _survivorship_meta_cols(uid_col)
    if any(c.lower() not in meta_cols for c in raw_cols):
        yield tbl, uid_col
        return
    input_tables = _resolve_survivorship_input_tables(cur, cfg)
    if not input_tables:
        yield tbl, uid_col
        return
    scored_src = find_scored_source_for_con(cur, store, str(raw_mv) if raw_mv else None, fallback_any=not raw_mv)
    use_comp = _clusters_use_composite_keys(cur, tbl, cfg, scored_src, input_tables, uid_col)
    src_canon_map = _configured_source_canon_map(cfg) if use_comp else {}
    branches, all_attrs = _build_source_enrich_branches(
        cur, cfg, input_tables, use_comp=use_comp, src_canon_map=src_canon_map, meta_cols=meta_cols
    )
    if not all_attrs:
        yield tbl, uid_col
        return
    low = {c.lower(): c for c in raw_cols}
    c_join_key = _clusters_uid_sql(
        set(low), alias="c", is_ms=use_comp, source_canon_map=src_canon_map, lower_pfx=True, uid_col=uid_col
    )
    src_expr = (
        f"COALESCE(c.{su.escape_identifier(low['source_dataset'])}, s.__fuse_src_ds)"
        if "source_dataset" in low
        else "s.__fuse_src_ds"
    )
    dedup_cols = ", ".join(["__fuse_jkey", "__fuse_src_ds", *(su.escape_identifier(c) for c in all_attrs)])
    attr_proj = ", ".join(f"s.{su.escape_identifier(c)}" for c in all_attrs)
    view_name = f"_fuse_enr_cl_{uuid.uuid4().hex[:8]}"
    q_view, q_tbl = su.escape_identifier(view_name), su.escape_identifier(tbl)
    cur.execute(
        f"CREATE OR REPLACE TEMP VIEW {q_view} AS "  # noqa: S608
        f"WITH src_union AS ({' UNION ALL BY NAME '.join(branches)}), "
        f"src_dedup AS (SELECT {dedup_cols} FROM src_union QUALIFY ROW_NUMBER() OVER (PARTITION BY __fuse_jkey ORDER BY __fuse_src_ds) = 1) "
        f"SELECT c.{su.escape_identifier(low.get('cluster_id', 'cluster_id'))} AS cluster_id, c.{su.escape_identifier(uid_col)}, {src_expr} AS source_dataset, {attr_proj} "
        f"FROM {q_tbl} c LEFT JOIN src_dedup s ON {c_join_key} = s.__fuse_jkey"
    )
    try:
        yield view_name, uid_col
    finally:
        with suppress(Exception):
            su.drop_rel(cur, view_name)


def preview_golden_records(
    cur: Any, store: Any, surv_cfg: SurvivorshipConfig, *, model_version: str | None = None, limit: int = 10
) -> dict[str, Any]:
    cfg = store.read_config() if store is not None else {}
    tbl = _resolve_export_clusters_table(cur, model_version)
    if tbl is None:
        return {
            "available_columns": [],
            "available_sources": _available_sources_from_cfg_and_table(cur, cfg, None, ()),
            "preview": [],
        }
    with _enriched_clusters_relation(cur, store, tbl, cfg, model_version) as (eff_tbl, uid_col):
        top_rows = cur.execute(
            f"SELECT CAST(cluster_id AS VARCHAR) AS cid FROM {su.escape_identifier(eff_tbl)} GROUP BY 1 ORDER BY CASE WHEN COUNT(*) > 1 THEN 0 ELSE 1 END, 1 LIMIT ?",  # noqa: S608
            [limit],
        ).fetchall()
        ordered_cids = [str(r[0] if r[0] is not None else "") for r in top_rows]
        cols, attr_cols, grouped = _group_cluster_rows(cur, eff_tbl, ordered_cids, uid_col=uid_col)
        with _fd_temp_tables(
            cur, eff_tbl, surv_cfg.fd_groups if ordered_cids else (), frozenset(attr_cols)
        ) as fd_tables:
            in_sql = ", ".join(su.sql_str(cid) for cid in ordered_cids)
            fd_indices = (
                _load_batch_fd_indices(cur, fd_tables, eff_tbl, f"CAST(cluster_id AS VARCHAR) IN ({in_sql})")
                if ordered_cids
                else {}
            )
            items: list[dict[str, Any]] = []
            for cid in ordered_cids:
                if recs := grouped.get(cid):
                    golden, conflicts = resolve_cluster_golden_record(recs, attr_cols, surv_cfg, fd_indices)
                    items.append(
                        {
                            "cluster_id": cid,
                            "cluster_size": len(recs),
                            "golden_record": golden,
                            "conflict_count": len(conflicts),
                            "conflicts": conflicts,
                        }
                    )
        return {
            "available_columns": attr_cols,
            "available_sources": _available_sources_from_cfg_and_table(cur, cfg, eff_tbl, cols),
            "preview": items,
        }


def _coerce_arrow_col(vals: list[Any]) -> list[Any]:
    types = {type(v) for v in vals if v is not None}
    if not types:
        return [None] * len(vals)
    if len(types) > 1 and not types <= {int, float}:
        return [None if v is None else str(v) for v in vals]
    return vals


def _insert_golden_batch(cur: Any, tmp_tbl: str, col_names: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    pydict = {c: _coerce_arrow_col([r.get(c) for r in rows]) for c in col_names}
    av = f"{tmp_tbl}_b_{uuid.uuid4().hex[:8]}"
    cur.register(av, pa.Table.from_pydict(pydict))
    try:
        sel = ", ".join(su.escape_identifier(c) for c in col_names)
        cur.execute(f"INSERT INTO {su.escape_identifier(tmp_tbl)} ({sel}) SELECT {sel} FROM {su.escape_identifier(av)}")  # noqa: S608
    finally:
        with suppress(Exception):
            cur.unregister(av)


def _create_empty_golden_temp_table(cur: Any, eff_tbl: str, attr_cols: Sequence[str], include_audit: bool) -> str:
    tmp_tbl = f"_fuse_golden_{uuid.uuid4().hex[:8]}"
    parts = [
        "CAST(NULL AS VARCHAR) AS cluster_id",
        "CAST(0 AS BIGINT) AS cluster_size",
        *(su.escape_identifier(c) for c in attr_cols),
    ]
    if include_audit:
        parts.extend(
            [
                "CAST(0 AS BIGINT) AS conflict_count",
                "CAST(NULL AS VARCHAR) AS conflicted_columns",
                "CAST(NULL AS VARCHAR) AS conflict_audit_json",
            ]
        )
    cur.execute(
        f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(tmp_tbl)} AS SELECT {', '.join(parts)} FROM {su.escape_identifier(eff_tbl)} WHERE FALSE"  # noqa: S608
    )
    return tmp_tbl


def _insert_golden_singletons_sql(
    cur: Any, tmp_tbl: str, eff_tbl: str, base_tbl: str, attr_cols: Sequence[str], include_audit: bool
) -> int:
    q_tmp, q_eff, q_base = su.escape_identifier(tmp_tbl), su.escape_identifier(eff_tbl), su.escape_identifier(base_tbl)
    attr_sel = [f"e.{su.escape_identifier(c)}" for c in attr_cols]
    audit_sel = (
        ["0::BIGINT AS conflict_count", "''::VARCHAR AS conflicted_columns", "'[]'::VARCHAR AS conflict_audit_json"]
        if include_audit
        else []
    )
    sel = ", ".join(
        [
            "COALESCE(CAST(e.cluster_id AS VARCHAR), '') AS cluster_id",
            "1::BIGINT AS cluster_size",
            *attr_sel,
            *audit_sel,
        ]
    )
    cur.execute(
        f"INSERT INTO {q_tmp} "  # noqa: S608
        f"WITH sg AS (SELECT COALESCE(CAST(cluster_id AS VARCHAR), '') AS __cid FROM {q_base} GROUP BY 1 HAVING COUNT(*) = 1) "
        f"SELECT {sel} FROM {q_eff} e SEMI JOIN sg ON COALESCE(CAST(e.cluster_id AS VARCHAR), '') = sg.__cid"
    )
    cnt_row = cur.execute(f"SELECT COUNT(*) FROM {q_tmp}").fetchone()  # noqa: S608
    return int((cnt_row or [0])[0] or 0)


def _golden_order_suffix(work_cols: Sequence[str], uid_col: str) -> str:
    low = {c.lower(): c for c in work_cols}
    tie_cols = [
        su.escape_identifier(low[k])
        for k in dict.fromkeys(("source_dataset", uid_col.lower(), "unique_id"))
        if k in low
    ]
    return f", {', '.join(tie_cols)}" if tie_cols else ""


def _build_golden_work_table(
    cur: Any, eff_tbl: str, base_tbl: str, work_cols: Sequence[str], uid_col: str, *, only_multi: bool
) -> tuple[str, int]:
    work_tbl = f"_fuse_gwork_{uuid.uuid4().hex[:8]}"
    q_work, q_eff, q_base = (
        su.escape_identifier(work_tbl),
        su.escape_identifier(eff_tbl),
        su.escape_identifier(base_tbl),
    )
    q_cols = ", ".join(f"e.{su.escape_identifier(c)}" for c in work_cols)
    ord_suffix = _golden_order_suffix(work_cols, uid_col)
    if only_multi:
        src_cte = (
            f"WITH mc AS (SELECT COALESCE(CAST(cluster_id AS VARCHAR), '') AS __cid FROM {q_base} GROUP BY 1 HAVING COUNT(*) > 1) "  # noqa: S608
            f"SELECT DENSE_RANK() OVER (ORDER BY COALESCE(CAST(e.cluster_id AS VARCHAR), ''))::BIGINT AS __cid_rk, "
            f"COALESCE(CAST(e.cluster_id AS VARCHAR), '') AS __cid, {q_cols} "
            f"FROM {q_eff} e SEMI JOIN mc ON COALESCE(CAST(e.cluster_id AS VARCHAR), '') = mc.__cid"
        )
    else:
        src_cte = (
            f"SELECT DENSE_RANK() OVER (ORDER BY COALESCE(CAST(e.cluster_id AS VARCHAR), ''))::BIGINT AS __cid_rk, "  # noqa: S608
            f"COALESCE(CAST(e.cluster_id AS VARCHAR), '') AS __cid, {q_cols} FROM {q_eff} e"
        )
    cur.execute(f"CREATE OR REPLACE TEMP TABLE {q_work} AS {src_cte} ORDER BY __cid_rk{ord_suffix}")
    max_row = cur.execute(f"SELECT COALESCE(MAX(__cid_rk), 0) FROM {q_work}").fetchone()  # noqa: S608
    return work_tbl, int((max_row or [0])[0] or 0)


def _resolve_golden_chunk(
    cur: Any,
    work_tbl: str,
    work_cols: Sequence[str],
    attr_cols: Sequence[str],
    uid_col: str,
    surv_cfg: SurvivorshipConfig,
    fd_tables: Mapping[tuple[str, ...], tuple[str, tuple[Any, ...]]],
    lo: int,
    hi: int,
    include_audit: bool,
) -> tuple[list[dict[str, Any]], int]:
    q_cols = ", ".join(su.escape_identifier(c) for c in work_cols)
    ord_suffix = _golden_order_suffix(work_cols, uid_col)
    raw_rows = cur.execute(
        f"SELECT __cid, {q_cols} FROM {su.escape_identifier(work_tbl)} WHERE __cid_rk BETWEEN ? AND ? ORDER BY __cid_rk{ord_suffix}",  # noqa: S608
        [lo, hi],
    ).fetchall()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for raw in raw_rows:
        grouped.setdefault(str(raw[0]), []).append(dict(zip(work_cols, raw[1:], strict=True)))
    fd_indices = (
        _load_batch_fd_indices(cur, fd_tables, work_tbl, f"__cid_rk BETWEEN {lo} AND {hi}") if fd_tables else {}
    )
    batch_rows: list[dict[str, Any]] = []
    conflicted = 0
    for cid, recs in grouped.items():
        golden, conflicts = resolve_cluster_golden_record(recs, attr_cols, surv_cfg, fd_indices)
        row: dict[str, Any] = {"cluster_id": cid, "cluster_size": len(recs), **golden}
        if conflicts:
            conflicted += 1
        if include_audit:
            row["conflict_count"] = len(conflicts)
            row["conflicted_columns"] = ",".join(str(c["column"]) for c in conflicts)
            row["conflict_audit_json"] = json.dumps(conflicts, sort_keys=True, separators=(",", ":"), default=str)
        batch_rows.append(row)
    return batch_rows, conflicted


def _materialize_golden_records_temp(
    cur: Any, store: Any, raw_mv: Any, include_audit_override: Any, req_cols: Any
) -> tuple[str, dict[str, Any]]:
    tbl = _resolve_export_clusters_table(cur, str(raw_mv) if raw_mv else None)
    if tbl is None:
        raise ValueError("No clusters table available for golden-record export.")
    cfg = store.read_config() if store is not None else {}
    raw_surv = parse_survivorship_config(cfg)
    surv_cfg = raw_surv if raw_surv.enabled else SurvivorshipConfig()
    include_audit = surv_cfg.conflict_audit if include_audit_override is None else bool(include_audit_override)
    with _enriched_clusters_relation(cur, store, tbl, cfg, raw_mv) as (eff_tbl, uid_col):
        eff_cols = su.describe_cols(cur, eff_tbl)
        meta_cols = _survivorship_meta_cols(uid_col)
        attr_cols = [c for c in eff_cols if c.lower() not in meta_cols]
        if req_cols:
            req_set = {str(c).lower() for c in req_cols}
            attr_cols = [c for c in attr_cols if c.lower() in req_set]
        col_names = [
            "cluster_id",
            "cluster_size",
            *attr_cols,
            *(["conflict_count", "conflicted_columns", "conflict_audit_json"] if include_audit else []),
        ]
        tmp_tbl = _create_empty_golden_temp_table(cur, eff_tbl, attr_cols, include_audit)
        extra_work = [
            c for c in eff_cols if c.lower() in {"source_dataset", uid_col.lower(), "unique_id"} and c not in attr_cols
        ]
        work_cols = [*attr_cols, *extra_work]
        with _fd_temp_tables(cur, eff_tbl, surv_cfg.fd_groups, frozenset(attr_cols)) as fd_tables:
            total_clusters = (
                _insert_golden_singletons_sql(cur, tmp_tbl, eff_tbl, tbl, attr_cols, include_audit)
                if not fd_tables
                else 0
            )
            work_tbl, max_rk = _build_golden_work_table(cur, eff_tbl, tbl, work_cols, uid_col, only_multi=not fd_tables)
            conflicted_clusters = 0
            try:
                for lo in range(1, max_rk + 1, _GOLDEN_CHUNK_CLUSTERS):
                    hi = min(lo + _GOLDEN_CHUNK_CLUSTERS - 1, max_rk)
                    batch_rows, batch_conf = _resolve_golden_chunk(
                        cur, work_tbl, work_cols, attr_cols, uid_col, surv_cfg, fd_tables, lo, hi, include_audit
                    )
                    _insert_golden_batch(cur, tmp_tbl, col_names, batch_rows)
                    total_clusters += len(batch_rows)
                    conflicted_clusters += batch_conf
            finally:
                with suppress(Exception):
                    su.drop_rel(cur, work_tbl)
    meta = {
        "export_type": "golden_records",
        "conflict_audit_enabled": include_audit,
        "golden_clusters_count": total_clusters,
        "conflicted_clusters_count": conflicted_clusters,
        "survivorship_rules": surv_cfg.model_dump(mode="json"),
    }
    return tmp_tbl, meta


def _materialize_mi_edges_temp(
    cur: Any,
    store: Any,
    raw_mv: Any,
    use_comp: bool,
    uid_col: str,
    src_canon_map: Mapping[str, str] | None,
    nodes_tbl: str,
) -> str | None:
    scored_src = find_scored_source_for_con(cur, store, str(raw_mv) if raw_mv else None, fallback_any=not raw_mv)
    sp_info = scored_pair_info(
        cur, use_comp, scored_src=scored_src, preferred_uid=uid_col, source_canon_map=src_canon_map
    )
    if sp_info is None:
        return None
    p_cols, sp_ref, sp_l, sp_r = sp_info
    low = {c.lower(): c for c in p_cols}
    if "match_probability" in low:
        raw_expr = f"CAST(s.{su.escape_identifier(low['match_probability'])} AS DOUBLE)"
        prob_expr = f"LEAST(1.0, GREATEST(0.0, {raw_expr}))"
    elif "match_weight" in low:
        raw_expr = f"CAST(s.{su.escape_identifier(low['match_weight'])} AS DOUBLE)"
        prob_expr = f"(1.0 / (1.0 + POW(2.0, -LEAST(50.0, GREATEST(-50.0, {raw_expr})))))"
    else:
        return None
    edges_tbl = f"_fuse_mi_edges_{uuid.uuid4().hex[:8]}"
    q_edges, q_nodes = su.escape_identifier(edges_tbl), su.escape_identifier(nodes_tbl)
    cur.execute(
        f"CREATE OR REPLACE TEMP TABLE {q_edges} AS "  # noqa: S608
        f"SELECT {sp_l} AS u, {sp_r} AS v, {prob_expr} AS prob, ROW_NUMBER() OVER (PARTITION BY {sp_l}, {sp_r} ORDER BY {prob_expr})::BIGINT AS eid "
        f"FROM {sp_ref} s "
        f"SEMI JOIN {q_nodes} n1 ON {sp_l} = n1.node "
        f"SEMI JOIN {q_nodes} n2 ON {sp_r} = n2.node "
        f"WHERE {sp_l} IS NOT NULL AND {sp_r} IS NOT NULL AND {sp_l} != {sp_r} "
        f"AND {raw_expr} IS NOT NULL AND isfinite({raw_expr}) AND {prob_expr} > 0.0"
    )
    return edges_tbl


def _run_mi_components_sql(
    cur: Any, edges_tbl: str | None, seed_val: int, comp_tbl: str, esym_tbl: str, hook_tbl: str
) -> None:
    q_comp, q_esym, q_hook = (
        su.escape_identifier(comp_tbl),
        su.escape_identifier(esym_tbl),
        su.escape_identifier(hook_tbl),
    )
    if edges_tbl is None:
        cur.execute(f"CREATE OR REPLACE TEMP TABLE {q_comp} (node VARCHAR, root VARCHAR)")
        return
    q_edges = su.escape_identifier(edges_tbl)
    cur.execute(
        f"CREATE OR REPLACE TEMP TABLE {q_esym} AS "  # noqa: S608
        f"WITH sampled AS (SELECT u, v FROM {q_edges} WHERE ((hash({int(seed_val)}::BIGINT, u, v, eid) >> 11)::DOUBLE / 9007199254740992.0) < prob) "
        f"SELECT DISTINCT u, v FROM (SELECT u, v FROM sampled UNION ALL SELECT v, u FROM sampled)"
    )
    cur.execute(f"CREATE OR REPLACE TEMP TABLE {q_comp} AS SELECT DISTINCT u AS node, u AS root FROM {q_esym}")  # noqa: S608
    if cur.execute(f"SELECT 1 FROM {q_comp} LIMIT 1").fetchone() is None:  # noqa: S608
        return
    while True:
        cur.execute(
            f"CREATE OR REPLACE TEMP TABLE {q_hook} AS "  # noqa: S608
            f"WITH edge_roots AS (SELECT c1.root AS r1, c2.root AS r2 FROM {q_esym} e JOIN {q_comp} c1 ON e.u = c1.node JOIN {q_comp} c2 ON e.v = c2.node WHERE c1.root != c2.root), "
            f"root_min AS (SELECT r1 AS r, MIN(LEAST(r1, r2)) AS new_r FROM edge_roots GROUP BY r1) "
            f"SELECT c.node, COALESCE(rm.new_r, c.root) AS root FROM {q_comp} c LEFT JOIN root_min rm ON c.root = rm.r"
        )
        if (
            cur.execute(
                f"SELECT 1 FROM {q_hook} h JOIN {q_comp} c ON h.node = c.node WHERE h.root != c.root LIMIT 1"  # noqa: S608
            ).fetchone()
            is None
        ):
            break
        cur.execute(
            f"CREATE OR REPLACE TEMP TABLE {q_comp} AS SELECT h.node, COALESCE(h2.root, h.root) AS root FROM {q_hook} h LEFT JOIN {q_hook} h2 ON h.root = h2.node"  # noqa: S608
        )


def _mi_imputation_estimands_sql(cur: Any, comp_tbl: str, total_nodes: int) -> tuple[float, float, float, float]:
    if total_nodes == 0:
        return 0.0, 0.0, 0.0, 0.0
    q_comp = su.escape_identifier(comp_tbl)
    row = cur.execute(
        f"WITH comp_sz AS (SELECT root, COUNT(*)::BIGINT AS sz FROM {q_comp} GROUP BY root), "  # noqa: S608
        f"agg AS (SELECT COUNT(*)::BIGINT AS k_act, COALESCE(SUM(sz), 0)::BIGINT AS n_act, ({total_nodes}::BIGINT - COALESCE(SUM(sz), 0)::BIGINT) + COUNT(*)::BIGINT AS k_tot FROM comp_sz) "
        f"SELECT a.k_tot, COALESCE(SUM(POW(cs.sz::DOUBLE - ({total_nodes}::DOUBLE / NULLIF(a.k_tot::DOUBLE, 0.0)), 2)), 0.0)::DOUBLE AS ss_act, ({total_nodes}::BIGINT - a.n_act)::BIGINT AS n_single "
        f"FROM agg a LEFT JOIN comp_sz cs ON TRUE GROUP BY a.k_tot, a.n_act"
    ).fetchone()
    k = int((row or [total_nodes, 0.0, total_nodes])[0] or total_nodes)
    ss_act = float((row or [total_nodes, 0.0, total_nodes])[1] or 0.0)
    n_single = int((row or [total_nodes, 0.0, total_nodes])[2] or 0)
    dup_rate = (total_nodes - k) / total_nodes
    dup_var = dup_rate * (1.0 - dup_rate) / total_nodes
    mean_sz = total_nodes / k
    ss_total = ss_act + n_single * (1.0 - mean_sz) ** 2
    size_var = ss_total / (k * (k - 1)) if k > 1 else 0.0
    return dup_rate, dup_var, mean_sz, size_var


def _write_rubin_pooled_sidecar(dest: Path, pooled_summary: Mapping[str, Any]) -> Path:
    sidecar = dest.with_name(f"{dest.name}.rubin_pooled.json")
    tmp = sidecar.with_name(f".{sidecar.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(dict(pooled_summary), indent=2), encoding="utf-8")
        su.replace_atomic(tmp, sidecar)
        return sidecar
    except Exception:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _mi_join_projection_sql(cols: Sequence[str], uid_col: str, attr_cols: Sequence[str]) -> tuple[str, list[str]]:
    src_col = next((c for c in cols if c.lower() == "source_dataset"), None)
    parts = [f"CAST(c.{su.escape_identifier(uid_col)} AS VARCHAR) AS unique_id"]
    out_names = ["unique_id"]
    if src_col is not None:
        parts.append(f"c.{su.escape_identifier(src_col)}")
        out_names.append(src_col)
    for c in attr_cols:
        parts.append(f"c.{su.escape_identifier(c)}")
        out_names.append(c)
    return ", ".join(parts), out_names


def _run_posterior_mi_loop(
    cur: Any,
    base_tbl: str,
    edges_tbl: str | None,
    out_names: Sequence[str],
    total_nodes: int,
    m_imputations: int,
    seed: int,
) -> tuple[str, dict[str, Any]]:
    tok = uuid.uuid4().hex[:8]
    tmp_tbl, comp_tbl, esym_tbl, hook_tbl = (
        f"_fuse_mi_{tok}",
        f"_fuse_mi_comp_{tok}",
        f"_fuse_mi_esym_{tok}",
        f"_fuse_mi_hook_{tok}",
    )
    q_tmp, q_base, q_comp = (
        su.escape_identifier(tmp_tbl),
        su.escape_identifier(base_tbl),
        su.escape_identifier(comp_tbl),
    )
    b_proj = ", ".join(f"b.{su.escape_identifier(c)}" for c in out_names)
    cur.execute(
        f"CREATE OR REPLACE TEMP TABLE {q_tmp} AS SELECT 0::INT AS imputation_id, NULL::VARCHAR AS cluster_id, {b_proj} FROM {q_base} b WHERE FALSE"  # noqa: S608
    )
    dup_est, dup_var, sz_est, sz_var = list[float](), list[float](), list[float](), list[float]()
    try:
        for m in range(1, m_imputations + 1):
            _run_mi_components_sql(cur, edges_tbl, seed + m, comp_tbl, esym_tbl, hook_tbl)
            d_est, d_v, s_est, s_v = _mi_imputation_estimands_sql(cur, comp_tbl, total_nodes)
            dup_est.append(d_est)
            dup_var.append(d_v)
            sz_est.append(s_est)
            sz_var.append(s_v)
            pfx = su.sql_str(f"mi_{m:02d}_")
            cur.execute(
                f"INSERT INTO {q_tmp} SELECT {m}::INT AS imputation_id, {pfx} || COALESCE(comp.root, b.__mi_uid) AS cluster_id, {b_proj} FROM {q_base} b LEFT JOIN {q_comp} comp ON b.__mi_uid = comp.node"  # noqa: S608
            )
    finally:
        for t in (comp_tbl, esym_tbl, hook_tbl):
            with suppress(Exception):
                su.drop_rel(cur, t)
    pooled = {
        "m_imputations": m_imputations,
        "seed": seed,
        "duplicate_rate": pool_rubin_rules(dup_est, dup_var),
        "mean_cluster_size": pool_rubin_rules(sz_est, sz_var),
    }
    return tmp_tbl, pooled


def _materialize_posterior_mi_temp(
    cur: Any, store: Any, raw_mv: Any, m_imputations: int
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    if m_imputations < 2:
        raise ValueError("mi_imputations must be at least 2 for Rubin's Rules pooling.")
    tbl = _resolve_export_clusters_table(cur, str(raw_mv) if raw_mv else None)
    if tbl is None:
        raise ValueError("No clusters table available for posterior MI export.")
    cfg = store.read_config() if store is not None else {}
    mv_seed, _ = _resolve_lineage_model(store, raw_mv)
    seed = mv_seed if mv_seed is not None else int(cfg.get("seed") or 42)
    raw_cols = su.describe_cols(cur, tbl)
    scored_src = find_scored_source_for_con(cur, store, str(raw_mv) if raw_mv else None, fallback_any=not raw_mv)
    tok = uuid.uuid4().hex[:8]
    base_tbl, nodes_tbl = f"_fuse_mi_base_{tok}", f"_fuse_mi_nodes_{tok}"
    edges_tbl: str | None = None
    try:
        with _enriched_clusters_relation(cur, store, tbl, cfg, raw_mv) as (eff_tbl, uid_col):
            use_comp = _clusters_use_composite_keys(
                cur, tbl, cfg, scored_src, _resolve_survivorship_input_tables(cur, cfg), uid_col
            )
            src_canon_map = _configured_source_canon_map(cfg) if use_comp else None
            uid_expr = _clusters_uid_sql(
                {c.lower() for c in raw_cols},
                alias="c",
                is_ms=use_comp,
                source_canon_map=src_canon_map,
                lower_pfx=True,
                uid_col=uid_col,
            )
            eff_cols = su.describe_cols(cur, eff_tbl)
            attr_cols = [c for c in eff_cols if c.lower() not in _survivorship_meta_cols(uid_col)]
            c_proj, out_names = _mi_join_projection_sql(eff_cols, uid_col, attr_cols)
            cur.execute(
                f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(base_tbl)} AS SELECT {uid_expr} AS __mi_uid, {c_proj} FROM {su.escape_identifier(eff_tbl)} c WHERE {uid_expr} IS NOT NULL"  # noqa: S608
            )
        cur.execute(
            f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(nodes_tbl)} AS SELECT DISTINCT __mi_uid AS node FROM {su.escape_identifier(base_tbl)}"  # noqa: S608
        )
        n_row = cur.execute(f"SELECT COUNT(*) FROM {su.escape_identifier(nodes_tbl)}").fetchone()  # noqa: S608
        total_nodes = int((n_row or [0])[0] or 0)
        edges_tbl = _materialize_mi_edges_temp(cur, store, raw_mv, use_comp, uid_col, src_canon_map, nodes_tbl)
        tmp_tbl, pooled = _run_posterior_mi_loop(cur, base_tbl, edges_tbl, out_names, total_nodes, m_imputations, seed)
    finally:
        for t in (edges_tbl, nodes_tbl, base_tbl):
            if t is not None:
                with suppress(Exception):
                    su.drop_rel(cur, t)
    meta = {"export_type": "posterior_mi", "mi_imputations": m_imputations, "rubin_pooled_estimates": pooled}
    return tmp_tbl, pooled, meta
