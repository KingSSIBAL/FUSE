"""Streaming DuckDB export to Excel (.xlsx), CSV/TSV, Parquet, GUILD lineage, and job runner."""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from collections import Counter
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sqlalchemy import select, text

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _model_version_variants
from fused_engine.ingest import _WIN_DEV_RE, ensure_excel_extension
from fused_engine.storage.models import Synonym

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fused_engine.storage.store import ProjectStore

type P = Path | str
EXCEL_MAX_DATA_ROWS = 1_048_575
_SP = "('=','+','-','@',CHR(9),CHR(13))"
_BAD_SHEET_RE, _BAD_FILE_RE = re.compile(r"[\\/?*:\[\]]"), re.compile(r'[<>:"/\\|?*\x00-\x1f]')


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
_LABELS_SELECT_SQL = f"SELECT {', '.join(_LABELS_COLS)} FROM labels_current"


_SCALAR_STR_RE = re.compile(r"(?:N?VAR)?CHAR(?:\(\d+\))?|BPCHAR|TEXT|STRING")


def _col_sql(col: str, ctype: str, san: bool) -> str:
    e, ct = su.escape_identifier(col), ctype.upper()
    if san and _SCALAR_STR_RE.fullmatch(ct.strip()) is not None:
        return f"CASE WHEN {e} IS NOT NULL AND SUBSTR({e}::VARCHAR,1,1) IN {_SP} THEN ''''||{e} ELSE {e} END AS {e}"
    return e


_WIN_DRIVE_ROOTS: tuple[str, ...] = tuple(f"{c}:\\" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _confine_export_path(raw_target: Path, allowed_root: str) -> str:
    resolved = os.path.normpath(os.path.realpath(raw_target))
    prefix = allowed_root if allowed_root.endswith(os.sep) else allowed_root + os.sep
    if not resolved.startswith(prefix) and os.path.normcase(resolved).startswith(os.path.normcase(prefix)):
        resolved = allowed_root + resolved[len(allowed_root) :]
    if not resolved.startswith(prefix):
        raise ValueError("Export destination must remain inside the project directory.")
    return resolved


def _resolve_local_export_abs(dest: Path) -> Path:
    resolved_abs = os.path.normpath(os.path.realpath(dest))
    if os.name == "nt":
        safe_root = next((r for r in _WIN_DRIVE_ROOTS if resolved_abs.startswith(r)), None)
        if safe_root is None or not resolved_abs.startswith(safe_root):
            raise ValueError("Export destination must reside on a local drive root.")
    elif not resolved_abs.startswith(os.sep):
        raise ValueError("Export destination must reside under the local filesystem root.")
    return Path(resolved_abs)


def _validate_export_leaf(raw: str) -> tuple[Path, str]:
    if raw.startswith("\\\\"):
        raise ValueError("UNC and Windows device paths are not permitted for exports.")
    dest, leaf = Path(raw), Path(raw).name
    if not leaf or leaf in (".", "..") or _BAD_FILE_RE.search(leaf):
        raise ValueError(f"Invalid export filename: {leaf!r}")
    if _WIN_DEV_RE.match(leaf):
        raise ValueError(f"Reserved Windows device name is not allowed: {raw}")
    return dest, leaf


def resolve_export_destination(destination_path: P, store: ProjectStore | None) -> Path:
    if not (raw := str(destination_path).strip()):
        raise ValueError("Destination path cannot be empty.")
    dest, leaf = _validate_export_leaf(raw)
    if store is not None and hasattr(store, "project_dir") and not getattr(store, "in_memory", False):
        proj_root = os.path.normpath(os.path.realpath(store.project_dir))
        exp_dir = Path(proj_root) / "exports"
        cand = dest if dest.is_absolute() else exp_dir / leaf
        try:
            dest_str = _confine_export_path(cand, proj_root)
        except ValueError:
            dest_str = _confine_export_path(exp_dir / leaf, proj_root)
        dest = Path(dest_str)
    else:
        dest = _resolve_local_export_abs(dest)
    if _WIN_DEV_RE.match(dest.name):
        raise ValueError(f"Reserved Windows device name is not allowed: {raw}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def _synonym_to_snapshot_dict(syn: Synonym) -> dict[str, Any]:
    return {"id": str(syn.id), "category": str(syn.category), "term": str(syn.term), "canonical": str(syn.canonical), "variants": [str(v) for v in (syn.variants_json or [])], "scope": str(syn.scope)}


def _collect_lineage_libraries(store: Any, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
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
        "libraries_snapshot": _collect_lineage_libraries(store, cfg),
        **{k: pr.get(k) for k in ("settings_hash16", "seed", "splink_version", "duckdb_version")},
    }
    sidecar = dest.with_name(f"{dest.name}.lineage.json")
    tmp = sidecar.with_name(f"{sidecar.name}.tmp")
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
        cur.execute(f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(tmp_lbl)} AS SELECT {cols} FROM {su.escape_identifier(av)}")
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
        cnt_row = cur.execute(f"SELECT COUNT(*) FROM {esc_t}{w_sql}").fetchone()
        n = int((cnt_row or [0])[0] or 0)
        if n > EXCEL_MAX_DATA_ROWS:
            raise ValueError(f"EXCEL_ROW_LIMIT_EXCEEDED: {n:,} > {EXCEL_MAX_DATA_ROWS:,}")
    raw_low = {str(c).lower() for c in (raw_columns or ())}
    tps = {str(r[0]).lower(): (str(r[0]), str(r[1])) for r in cur.execute(f"DESCRIBE {esc_t}").fetchall()}
    req_cols = [tps.get(str(c).lower(), (str(c), "")) for c in cols] if cols else list(tps.values())
    proj = [_col_sql(canon_c, ctype, san and canon_c.lower() not in raw_low) for canon_c, ctype in req_cols]
    return f"SELECT {', '.join(proj)} FROM {esc_t}{w_sql}"


def _write_atomic_export(cur: Any, sql: str, dest: Path, fmt: str, opts: str, store: Any, *, model_version: Any = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "xlsx":
        ensure_excel_extension(cur)
    part = dest.with_suffix(f"{dest.suffix}.part")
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
    c, rgs = kw.pop("compression", "ZSTD"), kw.pop("row_group_size", 122880)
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
    from fused_engine.storage.database import with_db_retry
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


def _column_value_counts(records: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> dict[str, Counter[Any]]:
    counts: dict[str, Counter[Any]] = {c: Counter() for c in columns}
    for rec in records:
        for c in columns:
            if (val := rec.get(c)) is not None:
                counts[c][val] += 1
    return counts


def _select_medoid(records: Sequence[Mapping[str, Any]], columns: Sequence[str], counts: Mapping[str, Counter[Any]]) -> dict[str, Any]:
    def _score(rec: Mapping[str, Any]) -> tuple[int, int]:
        agree = 0
        non_null = 0
        for c in columns:
            if (val := rec.get(c)) is not None:
                agree += counts[c][val] - 1
                non_null += 1
        return agree, non_null

    best = max(records, key=_score)
    return {c: best.get(c) for c in columns}


def _pick_best_fd_tuple(medoid_tuple: tuple[Any, ...], columns: Sequence[str], counts: Mapping[str, Counter[Any]], valid_fd_tuples: Sequence[tuple[Any, ...]]) -> dict[str, Any]:
    if not valid_fd_tuples:
        raise ValueError("valid_fd_tuples must not be empty when medoid requires repair.")
    n_cols = len(columns)
    for cand in valid_fd_tuples:
        if len(cand) != n_cols:
            raise ValueError(f"FD tuple length {len(cand)} does not match columns length {n_cols}.")
    col_totals = [sum(counts[c].values()) for c in columns]
    col_vocabs = [len(set(counts[c]) | {cand[i] for cand in valid_fd_tuples}) for i, c in enumerate(columns)]
    log2 = math.log(2.0)

    def _log_score(cand: tuple[Any, ...]) -> float:
        log_prob = 0.0
        agreements = 0
        for i, c in enumerate(columns):
            val = cand[i]
            log_prob += math.log((counts[c].get(val, 0) + 1.0) / (col_totals[i] + max(col_vocabs[i], 1)))
            if medoid_tuple[i] is not None and medoid_tuple[i] == val:
                agreements += 1
        return log_prob + agreements * log2

    best_tuple = max(valid_fd_tuples, key=_log_score)
    return dict(zip(columns, best_tuple, strict=True))


def resolve_golden_record_fd_mpd(records: Sequence[Mapping[str, Any]], columns: Sequence[str], valid_fd_tuples: Sequence[tuple[Any, ...]] | None = None) -> dict[str, Any]:
    """Resolve a cluster golden record via medoid anchoring and exact Unary-FD MPD survivorship."""
    if not records:
        raise ValueError("records must not be empty.")
    if not columns:
        return {}
    counts = _column_value_counts(records, columns)
    medoid = _select_medoid(records, columns, counts)
    if valid_fd_tuples is None:
        for c in columns:
            if medoid[c] is None and counts[c]:
                medoid[c] = counts[c].most_common(1)[0][0]
        return medoid
    medoid_tuple = tuple(medoid[c] for c in columns)
    if None not in medoid_tuple and medoid_tuple in set(valid_fd_tuples):
        return medoid
    return _pick_best_fd_tuple(medoid_tuple, columns, counts, valid_fd_tuples)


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


def pool_rubin_rules(estimates: Sequence[float], within_variances: Sequence[float]) -> dict[str, float]:
    """Pool M multiply-imputed estimates and within-imputation variances via Rubin's Rules."""
    m = _validate_rubin_inputs(estimates, within_variances)
    q_bar = sum(estimates) / m
    u_bar = sum(within_variances) / m
    b_var = sum((q - q_bar) ** 2 for q in estimates) / (m - 1)
    between_component = (1.0 + 1.0 / m) * b_var
    t_var = u_bar + between_component
    se = math.sqrt(t_var)
    df = math.inf if b_var == 0.0 else (m - 1) * (t_var / between_component) ** 2
    return {"q_bar": q_bar, "u_bar": u_bar, "b_var": b_var, "t_var": t_var, "se": se, "df": df}
