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
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sqlalchemy import select, text

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _clusters_uid_sql, _configured_source_canon_map, _model_version_variants, _qualify_uid_sql
from fused_engine.cluster.runner import resolve_clusters_uid_col
from fused_engine.ingest import _WIN_DEV_RE, ensure_excel_extension
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import ModelVersion, Synonym
from fused_engine.storage.store import find_scored_source_for_con

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fused_engine.storage.store import ProjectStore

type P = Path | str
EXCEL_MAX_DATA_ROWS = 1_048_575
_SP = "('=','+','-','@',CHR(9),CHR(10),CHR(13))"
_OPS = "('=','+','-','@')"
_WS_CHARS = "' ' || CHR(9) || CHR(10) || CHR(13)"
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


def _col_sql(col: str, ctype: str, san: bool, fmt: str = "csv") -> str:
    e, ct = su.escape_identifier(col), ctype.strip().upper()
    if not san or (ct and _SAFE_NON_FORMULA_TYPE_RE.fullmatch(ct)):
        return e
    if fmt == "parquet" and (ct.endswith("]") or ct.startswith(("STRUCT(", "MAP(", "LIST("))):
        return e
    s = f"({e}::VARCHAR)"
    cond = f"{e} IS NOT NULL AND (SUBSTR({s},1,1) IN {_SP} OR SUBSTR(LTRIM({s}, {_WS_CHARS}),1,1) IN {_OPS})"
    if not ct or _SCALAR_STR_RE.fullmatch(ct):
        return f"CASE WHEN {cond} THEN ''''||{e} ELSE {e} END AS {e}"
    return f"CASE WHEN {cond} THEN ''''||{s} ELSE {s} END AS {e}"


_WIN_DRIVE_ROOTS: tuple[str, ...] = tuple(f"{c}:\\" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _confine_export_path(raw_target: Path, allowed_root: str) -> str:
    resolved = os.path.normpath(os.path.realpath(raw_target))
    prefix = allowed_root if allowed_root.endswith(os.sep) else allowed_root + os.sep
    if not resolved.startswith(prefix) and os.path.normcase(resolved).startswith(os.path.normcase(prefix)):
        resolved = allowed_root + resolved[len(allowed_root) :]
    if not resolved.startswith(prefix):
        raise ValueError("Export destination must remain inside the project exports/ directory.")
    return resolved


def _resolve_local_export_abs(dest: Path) -> Path:
    resolved_abs = os.path.normpath(os.path.realpath(dest))
    if os.name == "nt":
        if resolved_abs[:3].upper() not in _WIN_DRIVE_ROOTS:
            raise ValueError("Export destination must reside on a local drive root.")
    elif not resolved_abs.startswith(os.sep):
        raise ValueError("Export destination must reside under the local filesystem root.")
    return Path(resolved_abs)


def _is_within_dir(target_real: str, root_real: str, *, strict_inside: bool = False) -> bool:
    t_norm, r_norm = os.path.normcase(target_real), os.path.normcase(root_real)
    if not strict_inside and t_norm == r_norm:
        return True
    prefix = r_norm if r_norm.endswith(os.sep) else r_norm + os.sep
    return t_norm.startswith(prefix)


def _check_export_traversal(raw: str, dest: Path) -> None:
    if raw.startswith(("\\\\", "//")):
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


def resolve_export_destination(destination_path: P, store: ProjectStore | None, *, allowed_suffixes: tuple[str, ...] = (), mkdir: bool = True) -> Path:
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
    return {"id": str(syn.id), "category": str(syn.category), "term": str(syn.term), "canonical": str(syn.canonical), "variants": [str(v) for v in (syn.variants_json or [])], "scope": str(syn.scope)}


def collect_lineage_libraries(store: Any, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    snapshot: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    if store is not None:
        with suppress(Exception), store.get_sqlite_session() as session:
            rows = sorted(session.scalars(select(Synonym).where(Synonym.scope == "project")), key=lambda x: (str(x.category), str(x.term).casefold()))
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


def write_guild_lineage_json(destination_path: P, store: Any = None, metadata: Any = None, *, model_version: Any = None) -> Path:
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
        cur.execute(f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(tmp_lbl)} AS SELECT {cols} FROM {su.escape_identifier(av)}")  # noqa: S608
    finally:
        with suppress(Exception):
            cur.unregister(av)
    return tmp_lbl


def _build_export_select_sql(cur: Any, tbl: str, fmt: str, cols: Any, where: str | None, san: bool, raw_columns: Any, *, skip_excel_count_check: bool = False) -> str:
    res_t = su.resolve_active_clusters_table(cur, tbl)
    if res_t is None and tbl == "clusters":
        fb = [f"NULL::VARCHAR AS {su.escape_identifier(c)}" for c in (cols or ["cluster_id", "unique_id"])]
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
    proj = [_col_sql(canon_c, ctype, san and canon_c.lower() not in raw_low, fmt) for canon_c, ctype in req_cols]
    return f"SELECT {', '.join(proj)} FROM {esc_t}{w_sql}"  # noqa: S608


def _write_atomic_export(cur: Any, sql: str, dest: Path, fmt: str, opts: str, store: Any, *, model_version: Any = None) -> Path:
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
        write_guild_lineage_json(dest, store=store, metadata={"export_format": fmt}, model_version=model_version)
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
        sql = _build_export_select_sql(cur, tbl, fmt, kw.get("columns"), where, bool(kw.get("sanitize_formulas", False)), kw.get("raw_columns"), skip_excel_count_check=bool(kw.get("skip_excel_count_check", False)))
        dest = Path(dest_in).resolve() if kw.get("prevalidated_dest") else resolve_export_destination(dest_in, store)
        return _write_atomic_export(cur, sql, dest, fmt, opts, store, model_version=kw.get("model_version"))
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
    cands = [f"{prefix}_{v}" for v in _model_version_variants(str(raw_mv))]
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


def run_export_job(ctx: Any) -> Path:
    store, p = ctx.store, ctx.params
    exp_type, raw_mv = p.get("export_type"), p.get("model_version")
    ctx.report_progress(0, 100)
    cur = ctx.get_duckdb_cursor()
    try:
        dest = resolve_export_destination(p["destination_path"], store)
        fmt = str(p.get("format") or "parquet").lower()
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
        actual_table = su.resolve_active_clusters_table(cur, target_table) or target_table
        ctx.report_progress(30, 100)
        base_kw: dict[str, Any] = {
            "destination_path": dest,
            "store": store,
            "con": cur,
            "table_name": actual_table,
            "columns": p.get("columns"),
            "where_clause": p.get("where_clause"),
            "skip_excel_count_check": bool(p.get("_excel_count_checked", False)),
            "model_version": raw_mv,
            "prevalidated_dest": True,
        }
        if fmt in ("excel", "xlsx") or str(exp_type or "").lower() == "excel":
            out = export_to_excel(**base_kw, sanitize_formulas=bool(p.get("sanitize_formulas", True)))
        elif fmt in ("csv", "tsv"):
            out = export_to_csv(**base_kw, sanitize_formulas=bool(p.get("sanitize_formulas", True)), delimiter="\t" if fmt == "tsv" else ",")
        elif fmt == "parquet":
            out = export_to_parquet(**base_kw)
        else:
            raise ValueError(f"Unsupported export format: {p.get('format')}")
        _save_export_resolved_path(store, str(getattr(ctx, "job_id", "") or ""), out)
        with suppress(Exception):
            store.mark_stage_done("export")
        ctx.report_progress(100, 100)
        return out
    finally:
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
    return con.execute(f"SELECT 1 FROM {scored_src} WHERE {sl_c} != (SELECT {sl_c} FROM {scored_src} LIMIT 1) LIMIT 1").fetchone() is not None  # noqa: S608


def is_multisource_clusters(con: Any, clusters_tbl: str, cfg: Mapping[str, Any] | None, *, scored_src: str | None = '"scored_pairs"') -> bool:
    if "source_dataset" in {c.lower() for c in su.describe_cols(con, clusters_tbl)}:
        return True
    eff_cfg = dict(cfg) if cfg else {}
    if sources := (eff_cfg.get("sources") or []):
        return su.resolve_link_type(eff_cfg, len(sources)) != "dedupe_only"
    if eff_cfg and su.normalize_link_mode(eff_cfg.get("link_mode")) in ("dedupe", "dedupe_only"):
        return False
    return _scored_source_has_multiple_datasets(con, scored_src)


def scored_pair_info(con: Any, use_composite: bool, *, scored_src: str | None = '"scored_pairs"', preferred_uid: str | None = None, source_canon_map: Mapping[str, str] | None = None) -> tuple[list[str], str, str, str] | None:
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
        sl, sr = f"s.{su.escape_identifier(lmap['source_dataset_l'])}", f"s.{su.escape_identifier(lmap['source_dataset_r'])}"
        return p_cols, scored_src, _qualify_uid_sql(ql, sl, source_canon_map, lower_pfx=True), _qualify_uid_sql(qr, sr, source_canon_map, lower_pfx=True)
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
        mv = next((m for ver in _model_version_variants(target_mv) if (m := s.get(ModelVersion, ver)) is not None), None) if target_mv else None
        if mv is None and not req_mv:
            mv = s.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True))) or s.scalar(select(ModelVersion).order_by(ModelVersion.created_at.desc()))
        if mv is not None:
            return mv.version, float(mv.threshold_weight)
    return None, 0.0


def _resolve_export_clusters_table(con: Any, raw_mv: str | None) -> str | None:
    if raw_mv:
        cands = [f"clusters_{v}" for v in _model_version_variants(raw_mv)]
        return next((t for t in cands if su.SAFE_IDENTIFIER_REGEX.match(t) and su.table_exists(con, t)), None)
    return su.resolve_active_clusters_table(con)


def _create_weighted_clusters_export_view(con: Any, store: Any, tbl: str, raw_mv: str | None) -> str | None:
    cl_cols = su.describe_cols(con, tbl)
    if {"min_weight", "max_weight", "mean_weight"} <= {c.lower() for c in cl_cols}:
        return None
    cfg = store.read_config() if store is not None else {}
    req_mv = raw_mv.strip() or None if isinstance(raw_mv, str) else None
    target_mv = req_mv or str(cfg.get("active_model_version") or "").strip()
    found_ver, threshold = _lookup_export_model_threshold(store, target_mv, req_mv) if store is not None else (None, 0.0)
    scored_src = find_scored_source_for_con(con, store, found_ver or req_mv, fallback_any=req_mv is None)
    q_tbl = su.escape_identifier(tbl)
    c_uid_col = resolve_clusters_uid_col(con, tbl, cfg)
    use_comp = is_multisource_clusters(con, tbl, cfg, scored_src=scored_src)
    src_canon_map = _configured_source_canon_map(cfg) if use_comp else None
    sp_info = scored_pair_info(con, use_comp, scored_src=scored_src, preferred_uid=su.preferred_uid_from_cfg(cfg) or c_uid_col, source_canon_map=src_canon_map)
    proj_cols = ", ".join(f"c.{su.escape_identifier(c)}" for c in cl_cols)
    view_name = f"_fused_exp_clusters_{uuid.uuid4().hex[:8]}"
    q_view = su.escape_identifier(view_name)
    if sp_info is None:
        con.execute(f"CREATE OR REPLACE VIEW {q_view} AS SELECT {proj_cols}, NULL::DOUBLE AS min_weight, NULL::DOUBLE AS max_weight, NULL::DOUBLE AS mean_weight FROM {q_tbl} c")  # noqa: S608
        return view_name
    m_uid = _clusters_uid_sql({c.lower() for c in cl_cols}, alias="c", is_ms=use_comp, source_canon_map=src_canon_map, lower_pfx=True, uid_col=c_uid_col)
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


def execute_clusters_export_job(ctx: Any) -> Path:
    view_name: str | None = None
    orig_params = dict(ctx.params or {})
    raw_mv = str(orig_params["model_version"]) if orig_params.get("model_version") else None
    excel_checked = False
    try:
        con = ctx.get_duckdb_cursor()
        try:
            if (tbl := _resolve_export_clusters_table(con, raw_mv)) is not None:
                view_name = _create_weighted_clusters_export_view(con, ctx.store, tbl, raw_mv)
                excel_checked = _check_excel_cluster_row_limit(con, view_name or tbl, orig_params)
        finally:
            with suppress(Exception):
                con.close()
        if view_name is not None or excel_checked:
            ctx.params = {**orig_params, **({"table_name": view_name} if view_name is not None else {}), **({"_excel_count_checked": True} if excel_checked else {})}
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
        items = sorted(((_canon_tie_key(k), _freeze_hashable(k), _freeze_hashable(v)) for k, v in val.items()), key=lambda t: t[0])
        return ("__dict__", tuple((fk, fv) for _, fk, fv in items))
    if isinstance(val, (set, frozenset)):
        items_s = sorted(((_canon_tie_key(x), _freeze_hashable(x)) for x in val), key=lambda t: t[0])
        return ("__set__", tuple(fx for _, fx in items_s))
    return bytes(val) if isinstance(val, bytearray) else val


def _column_value_counts(records: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> tuple[dict[str, Counter[Any]], dict[str, dict[Any, Any]]]:
    counts: dict[str, Counter[Any]] = {c: Counter() for c in columns}
    orig_vals: dict[str, dict[Any, Any]] = {c: {} for c in columns}
    for rec in records:
        for c in columns:
            if (val := rec.get(c)) is not None:
                fk = _freeze_hashable(val)
                counts[c][fk] += 1
                orig_vals[c].setdefault(fk, val)
    return counts, orig_vals


def _select_medoid(records: Sequence[Mapping[str, Any]], columns: Sequence[str], counts: Mapping[str, Counter[Any]]) -> dict[str, Any]:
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


def _pick_best_fd_tuple(medoid_tuple: tuple[Any, ...], medoid_frozen: tuple[Any, ...], columns: Sequence[str], counts: Mapping[str, Counter[Any]], valid_fd_tuples: Sequence[tuple[Any, ...]]) -> dict[str, Any]:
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


def _fill_medoid_nulls(medoid: dict[str, Any], columns: Sequence[str], counts: Mapping[str, Counter[Any]], orig_vals: Mapping[str, Mapping[Any, Any]]) -> dict[str, Any]:
    for c in columns:
        if medoid[c] is None and counts[c]:
            best_fk = min(counts[c], key=lambda fk: (-counts[c][fk], _canon_tie_key(orig_vals[c][fk])))
            medoid[c] = orig_vals[c][best_fk]
    return medoid


def resolve_golden_record_fd_mpd(records: Sequence[Mapping[str, Any]], columns: Sequence[str], valid_fd_tuples: Sequence[tuple[Any, ...]] | None = None) -> dict[str, Any]:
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
