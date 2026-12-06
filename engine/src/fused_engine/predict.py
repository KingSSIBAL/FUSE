"""Prediction resource preflight, 1D slice blocking (P-04), skinny scoring (P-03), and review pool (P-16)."""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import pyarrow.parquet as pq

from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.splink_layer import predict as _sp
from fused_engine.splink_layer import tf as _tf
from fused_engine.splink_layer._compat import drop_created_tables, drop_sdfs
from fused_engine.splink_layer.predict import compute_pool_flip_rate as compute_pool_flip_rate
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import drop_temp_views, prepare_widened_multisource_views
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import ModelVersion, canonical_model_version_id
from fused_engine.storage.store import _active_ver, _ver_key

if TYPE_CHECKING:
    from fused_engine.schemas import JobContext
    from fused_engine.splink_layer.predict import Linker

BLOCKING_PARTITION_SIZE: int = 2_000_000
PARTITION_ARROW_BATCH_SIZE: int = 250_000
MAX_AUTO_BLOCK_SLICES: int = 256
_PROGRESS_TOTAL: int = 1000
_BASE_EMPTY = (
    ("join_key_l", "CAST(0 AS BIGINT) AS join_key_l"),
    ("join_key_r", "CAST(0 AS BIGINT) AS join_key_r"),
    ("match_key", "CAST('0' AS VARCHAR) AS match_key"),
    ("match_weight", "CAST(0.0 AS DOUBLE) AS match_weight"),
    ("match_probability", "CAST(0.0 AS DOUBLE) AS match_probability"),
    ("pair_id", "CAST(0 AS UBIGINT) AS pair_id"),
)


class InsufficientDiskError(Exception):
    pass


@dataclass(frozen=True)
class PredictResourceEstimate:
    estimated_pairs: int
    projected_disk_bytes: int
    estimated_duration_s: float
    disk_available_bytes: int
    allowed: bool
    warning: str | None = None

    @property
    def estimated_disk_bytes(self) -> int:
        return self.projected_disk_bytes

    @property
    def is_feasible(self) -> bool:
        return self.allowed


def _rule_arrays(r: Any) -> list[str] | None:
    raw = r.get("arrays_to_explode") if isinstance(r, dict) else getattr(r, "arrays_to_explode", None)
    return [str(c) for c in raw if c] if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else None


def _normalize_rule(r: Any, idx: int) -> dict[str, Any]:
    rid = f"rule_{idx + 1}"
    if isinstance(r, str):
        return {"id": rid, "rule_sql": r}
    arr = _rule_arrays(r)
    extra = {"arrays_to_explode": arr} if arr is not None else {}
    if isinstance(r, dict):
        return {"id": str(r.get("id", rid)), "rule_sql": str(r.get("sql") or bc.extract_rule_sql(r)), **extra}
    sql = getattr(r, "_engine_sql", getattr(r, "sql_condition", None))
    return {
        "id": str(getattr(r, "id", None) or rid),
        "rule_sql": str(sql) if sql is not None else bc.extract_rule_sql(r),
        **extra,
    }


def _register_or_validate_input_ref(con: duckdb.DuckDBPyConnection, alias: str, ref: Any, tvs: list[str]) -> str:
    if isinstance(ref, str):
        try:
            con.execute(f"SELECT 1 FROM {su.escape_identifier(ref)} LIMIT 0")  # noqa: S608
        except Exception as exc:
            if type(exc).__name__ in ("JobCancelledException", "InterruptException"):
                raise
            raise ValueError(f"Table '{ref}' does not exist in DuckDB catalog: {exc}") from exc
        return ref
    if isinstance(ref, duckdb.DuckDBPyRelation):
        con.register(vn := f"_fuse_preflight_rel_{abs(hash(alias))}_{id(ref)}", ref)
        tvs.append(vn)
        return vn
    raise TypeError(f"Unsupported table reference type for '{alias}': {type(ref)}")


def _normalize_input_tables(
    con: duckdb.DuckDBPyConnection, input_tables: Mapping[str, str | duckdb.DuckDBPyRelation] | Sequence[str] | str
) -> tuple[dict[str, str], list[str]]:
    if isinstance(input_tables, str):
        items: list[tuple[str, Any]] = [(input_tables, input_tables)]
    elif isinstance(input_tables, Mapping):
        items = list(input_tables.items())
    elif isinstance(input_tables, Sequence):
        items = [(f"table_{i}", ref) for i, ref in enumerate(input_tables)]
    else:
        raise TypeError(f"Unsupported input_tables type: {type(input_tables)}")
    tvs: list[str] = []
    norm = {alias: _register_or_validate_input_ref(con, alias, ref, tvs) for alias, ref in items}
    return norm, tvs


def _resolve_avail_disk(project_dir: Path | str | None, disk_free_bytes: int | None) -> int:
    if disk_free_bytes is not None:
        return int(disk_free_bytes)
    with contextlib.suppress(Exception):
        u: Any = shutil.disk_usage(Path(project_dir) if project_dir is not None else Path.cwd())
        if hasattr(u, "free"):
            return int(u.free)
        return int(u[2] if isinstance(u, (tuple, list)) and len(u) >= 3 else u)
    return 10 * 1024**3


def _fallback_est_pairs(con: duckdb.DuckDBPyConnection, norm_tables: dict[str, str], store: Any, link_type: str) -> int:
    lt_n = su.normalize_link_mode(link_type)
    tbl_list = list(norm_tables.values())
    targets = tbl_list if lt_n not in ("dedupe", "dedupe_only") and len(tbl_list) > 1 else [tbl_list[0]]
    cnts = [su.count_table_rows(con, tbl, store) for tbl in targets]
    return min(sum(cnts) * 20, bc.total_pairs_from_counts(cnts, lt_n))


def _estimate_enabled_pairs(
    con: duckdb.DuckDBPyConnection,
    norm_tables: dict[str, str],
    enabled: list[Any],
    sample_fraction: float,
    store: Any,
    link_type: str,
) -> int:
    sprop = float(sample_fraction) if 0.0 < sample_fraction < 1.0 else None
    try:
        norm_rules = [_normalize_rule(r, i) for i, r in enumerate(enabled)]
        res = bc.count_comparisons(
            con=con,
            input_tables=norm_tables,
            rules=norm_rules,
            record_sample_proportion=sprop,
            store=store,
            link_type=link_type,
        )
        return res[-1].cumulative_pair_count if res else 0
    except Exception as exc:
        if type(exc).__name__ in ("JobCancelledException", "InterruptException"):
            raise
        if (c := getattr(con, "_ctx", None)) is not None:
            c.check_cancelled()
        return _fallback_est_pairs(con, norm_tables, store, link_type)


def estimate_predict_resources(
    con: duckdb.DuckDBPyConnection,
    input_tables: Mapping[str, str | duckdb.DuckDBPyRelation] | Sequence[str] | str,
    rules: list[str] | list[dict[str, Any]] | list[Any],
    sample_fraction: float = 0.05,
    project_dir: Path | str | None = None,
    disk_free_bytes: int | None = None,
    buffer_bytes: int = 2 * 1024**3,
    bytes_per_pair: int = 80,
    raise_if_insufficient: bool = False,
    *,
    store: Any = None,
    link_type: str = "dedupe_only",
) -> PredictResourceEstimate:
    avail = _resolve_avail_disk(project_dir, disk_free_bytes)
    norm_tables, temp_views = _normalize_input_tables(con, input_tables)
    enabled = [r for r in rules if bc.is_rule_enabled(r)] if rules else []
    try:
        est_pairs = (
            _estimate_enabled_pairs(con, norm_tables, enabled, sample_fraction, store, link_type) if enabled else 0
        )
    finally:
        for tv in temp_views:
            with contextlib.suppress(Exception):
                con.unregister(tv)
    proj = int(est_pairs * bytes_per_pair)
    dur = round(max(0.1, est_pairs / 10_000.0), 2)
    req = proj + buffer_bytes
    allowed = avail >= req
    warn: str | None = None
    if not allowed:
        gb = 1024**3
        warn = f"Insufficient disk space for prediction: available {avail / gb:.2f} GB, required {req / gb:.2f} GB (projected {proj / gb:.2f} GB + {buffer_bytes / gb:.2f} GB safety buffer)."
        if raise_if_insufficient:
            raise InsufficientDiskError(warn)
    return PredictResourceEstimate(est_pairs, proj, dur, avail, allowed, warn)


def _valid_parquet_files(paths: Iterable[Path]) -> list[Path]:
    return [f for f in paths if f.is_file() and su.is_valid_parquet(f)]


def _part_sort_key(p: Path) -> tuple[int, int, str]:
    if m := re.search(r"(?:blocked|scored)_slice_(\d+)(?:_(\d+))?_part_(\d+)$", p.stem):
        s_idx = int(m.group(1)) if m.group(2) is None else int(m.group(1)) * 1_000_000 + int(m.group(2))
        return (s_idx, int(m.group(3)), p.name)
    if m2 := re.search(r"_part_(\d+)$", p.stem):
        return (0, int(m2.group(1)), p.name)
    return (0, 0, p.name)


def _resolve_scored_paths(src: Path | Sequence[Path | str] | str) -> list[Path]:
    if isinstance(src, (list, tuple)):
        out = [Path(x).resolve() for x in src]
        if bad := next((p for p in out if not p.is_file()), None):
            raise FileNotFoundError(f"Scored file does not exist: '{bad}'")
        return out
    if isinstance(src, (str, Path)):
        p = Path(src).resolve()
        if p.is_dir():
            return sorted(_valid_parquet_files(p.glob("*.parquet")), key=_part_sort_key)
        if p.is_file():
            return [p]
        if p.parent.is_dir() and ("*" in p.name or "?" in p.name):
            return sorted((f for f in p.parent.glob(p.name) if f.is_file()), key=_part_sort_key)
        raise FileNotFoundError(f"Scored directory or file does not exist: '{p}'")
    raise TypeError(f"Unsupported scored_dir_or_files type: {type(src)}")


def _jk_expr(
    cols: list[str], col_map: Mapping[str, str], s: str, preferred_uid: str | None = None, *, multi_source: bool = False
) -> str:
    uid = su.resolve_pair_id_col(cols, s, preferred_uid=preferred_uid)
    if expr := su.format_join_key_expr(
        uid, col_map.get(f"source_dataset_{s}"), col_map.get(f"join_key_{s}"), s, multi_source=multi_source
    ):
        return expr
    raise ValueError(f"Scored input files must contain 'join_key_{s}' or 'unique_id_{s}' column. Found: {cols}")


def _infer_pool_multi_source(
    con: duckdb.DuckDBPyConnection, input_paths: list[Path], col_map: Mapping[str, str], multi_source: bool | None
) -> bool:
    if multi_source is not None:
        return multi_source
    src_l = col_map.get("source_dataset_l")
    src_r = col_map.get("source_dataset_r")
    if not src_l or not src_r:
        return False
    flist = ", ".join(su.sql_str(p) for p in input_paths)
    c_sl = su.canon_src_sql(su.escape_identifier(src_l))
    c_sr = su.canon_src_sql(su.escape_identifier(src_r))
    with contextlib.suppress(Exception):
        q = f"SELECT 1 FROM read_parquet([{flist}], union_by_name=true) WHERE {c_sl} != {c_sr} LIMIT 1"  # noqa: S608
        return con.execute(q).fetchone() is not None
    return False


def _write_empty_pool(con: duckdb.DuckDBPyConnection, input_paths: list[Path], target_path: Path) -> Path:
    if input_paths:
        cols, bnames = list(pq.read_schema(input_paths[0]).names), {k for k, _ in _BASE_EMPTY}
        col_map = {c.lower(): c for c in cols}
        sel = [su.escape_identifier(col_map[k]) if k in col_map else ex for k, ex in _BASE_EMPTY] + [
            su.escape_identifier(c) for c in cols if c.lower() not in bnames
        ]
        q_empty = f"SELECT {', '.join(sel)} FROM read_parquet({su.sql_str(input_paths[0])}) WHERE 1=0"  # noqa: S608
    else:
        q_empty = f"SELECT {', '.join(ex for _, ex in _BASE_EMPTY)} WHERE 1=0"
    su.copy_parquet_atomic(con, q_empty, target_path)
    return target_path


def generate_review_pool(
    con: duckdb.DuckDBPyConnection,
    scored_dir_or_files: Path | Sequence[Path | str] | str,
    output_path: Path | str,
    threshold_weight: float = 0.0,
    pool_size: int = 200_000,
    boundary_width: float = 6.0,
    seed: int = 42,
    *,
    preferred_uid: str | None = None,
    multi_source: bool | None = None,
) -> Path:
    if not str(output_path).endswith(".parquet"):
        raise ValueError(f"output_path must end with '.parquet', got '{output_path}'")
    target_path = Path(output_path).resolve()
    input_paths = _resolve_scored_paths(scored_dir_or_files)
    if not input_paths or pool_size <= 0 or sum(pq.read_metadata(p).num_rows for p in input_paths) == 0:
        return _write_empty_pool(con, input_paths, target_path)
    cols = list(pq.read_schema(input_paths[0]).names)
    col_map = {c.lower(): c for c in cols}
    if (mw_col := col_map.get("match_weight")) is None:
        raise ValueError(f"Scored input files must contain 'match_weight' column. Found columns: {cols}")
    is_multi = _infer_pool_multi_source(con, input_paths, col_map, multi_source)
    q_mw = su.escape_identifier(mw_col)
    def_jk_l = col_map.get("join_key_l", "join_key_l")
    def_jk_r = col_map.get("join_key_r", "join_key_r")
    uid_l = su.resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default=def_jk_l) or def_jk_l
    uid_r = su.resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default=def_jk_r) or def_jk_r
    q_uid_l = su.escape_identifier(uid_l)
    q_uid_r = su.escape_identifier(uid_r)
    exprs = [su.escape_identifier(c) for c in cols]
    names = list(cols)
    mp_expr = f"1.0 / (1.0 + pow(2.0, -{q_mw})) AS {su.escape_identifier('match_probability')}"
    for cn, ce in (
        ("join_key_l", _jk_expr(cols, col_map, "l", preferred_uid=preferred_uid, multi_source=is_multi)),
        ("join_key_r", _jk_expr(cols, col_map, "r", preferred_uid=preferred_uid, multi_source=is_multi)),
        ("unique_id_l", f"{q_uid_l} AS {su.escape_identifier('unique_id_l')}"),
        ("unique_id_r", f"{q_uid_r} AS {su.escape_identifier('unique_id_r')}"),
        ("match_key", "'0' AS match_key"),
        ("match_probability", mp_expr),
    ):
        if cn.lower() not in col_map:
            exprs.append(ce)
            names.append(cn)
    names_lower = {n.lower() for n in names}
    acols = ", ".join(su.escape_identifier(c) for c in names)
    flist = ", ".join(su.sql_str(p) for p in input_paths)
    sl = (
        f"COALESCE(CAST({su.escape_identifier(src_l)} AS VARCHAR), 'default')"
        if (src_l := col_map.get("source_dataset_l"))
        else "'default'"
    )
    sr = (
        f"COALESCE(CAST({su.escape_identifier(src_r)} AS VARCHAR), 'default')"
        if (src_r := col_map.get("source_dataset_r"))
        else "'default'"
    )
    q_pid = su.escape_identifier(col_map.get("pair_id", "pair_id"))
    pid_sel = "" if "pair_id" in names_lower else f", {_sp.canonical_pair_id_sql(sl, q_uid_l, sr, q_uid_r)} AS {q_pid}"
    eff_seed = su.resolve_project_seed(override_seed=seed)
    q = (
        f"WITH sampled AS ("  # noqa: S608
        f"SELECT {acols} FROM (SELECT {', '.join(exprs)} FROM read_parquet([{flist}], union_by_name=true) WHERE ABS({q_mw} - {float(threshold_weight)}) <= {float(boundary_width)}) "
        f"USING SAMPLE reservoir({int(pool_size)} ROWS) REPEATABLE ({eff_seed})"
        f") SELECT {acols}{pid_sel} FROM sampled ORDER BY {q_uid_l}, {q_uid_r}, {q_pid}"
    )
    su.copy_parquet_atomic(con, q, target_path)
    return target_path


def compute_table_fingerprint(con: duckdb.DuckDBPyConnection, table_name: str, logical_name: str | None = None) -> str:
    clean, disp = table_name.strip('"'), (logical_name or table_name).strip('"')
    try:
        esc = su.escape_identifier(clean)
        if (cnt_r := con.execute(f"SELECT COUNT(*) FROM {esc}").fetchone()) is None:  # noqa: S608
            raise ValueError(f"Table '{clean}' returned no count result")
        info = con.execute(f"DESCRIBE {esc}").fetchall()
    except Exception as exc:
        if type(exc).__name__ in ("JobCancelledException", "InterruptException"):
            raise
        raise ValueError(f"Table '{clean}' does not exist or cannot be queried: {exc}") from exc
    return f"{disp}:{cnt_r[0]}:{';'.join(f'{c[0]}:{c[1]}' for c in info)}"


def _rule_hash_token(r: Any) -> str:
    if isinstance(r, dict):
        s = str(r.get("sql") or bc.extract_rule_sql(r)).strip()
    else:
        sql = next((v for k in ("_engine_sql", "sql_condition", "sql") if (v := getattr(r, k, None)) is not None), None)
        s = (str(sql) if sql is not None else bc.extract_rule_sql(r)).strip()
    arr = _rule_arrays(r)
    return f"{s}|arr={','.join(arr)}" if (s and arr is not None) else s


def _blocking_table_entries(
    con: duckdb.DuckDBPyConnection,
    input_tables: Mapping[str, str | duckdb.DuckDBPyRelation] | Sequence[str] | str,
    tvs: list[str],
) -> list[tuple[str, str]]:
    if isinstance(input_tables, str):
        return [(c := input_tables.strip('"'), c)]
    if isinstance(input_tables, Mapping):
        entries: list[tuple[str, str]] = []
        for alias, ref in sorted(input_tables.items()):
            if isinstance(ref, duckdb.DuckDBPyRelation):
                con.register(vn := f"_input_view_{alias}", ref)
                tvs.append(vn)
                entries.append((alias, vn))
            else:
                entries.append((c := str(ref).strip('"'), c))
        return entries
    if isinstance(input_tables, Sequence):
        return [(c := str(t).strip('"'), c) for t in input_tables]
    raise TypeError(f"Unsupported input_tables type: {type(input_tables)}")


def _resolve_metablocking_cfg(
    cfg: Mapping[str, Any] | None, params: Mapping[str, Any] | None = None
) -> tuple[bool, bc.MetaBlockingMode, int, int]:
    raw = (
        (params or {}).get("metablocking")
        if (params and params.get("metablocking") is not None)
        else (cfg or {}).get("metablocking")
    )
    if raw is None:
        return False, "arcs_rcnp", 15, 400
    getter = raw.get if isinstance(raw, Mapping) else lambda k, d=None: getattr(raw, k, d)
    enabled = bool(getter("enabled", False))
    raw_method = getter("method", None)
    if raw_method in ("arcs_rcnp", "cbs_cnp"):
        mode: bc.MetaBlockingMode = raw_method
    else:
        mode = "cbs_cnp" if getter("weighting_scheme", None) == "cbs" else "arcs_rcnp"
    k_val = int(getter("k", None) or getter("top_k", None) or 15)
    max_blk = int(getter("max_block_size", None) or 400)
    return enabled, mode, k_val, max_blk


def compute_blocking_hash(
    con: duckdb.DuckDBPyConnection,
    input_tables: Mapping[str, str | duckdb.DuckDBPyRelation] | Sequence[str] | str,
    rules: Sequence[Any],
    hash_len: int = 16,
    *,
    link_type: str | None = None,
    metablocking: Mapping[str, Any] | None = None,
) -> str:
    nrules = sorted(s for r in rules if bc.is_rule_enabled(r) and (s := _rule_hash_token(r)))
    tvs: list[str] = []
    try:
        entries = _blocking_table_entries(con, input_tables, tvs)
        fps = [compute_table_fingerprint(con, phys, logical_name=log) for log, phys in sorted(entries)]
        eff_lt = "dedupe_only" if len(entries) < 2 else su.canonical_link_type(link_type, default="link_only")
        base_payload = f"{'|'.join(nrules)}||{'|'.join(fps)}"
        payload = base_payload if (len(entries) < 2 or eff_lt == "link_only") else f"{eff_lt}||{base_payload}"
        mb_on, mb_mode, mb_k, mb_max = _resolve_metablocking_cfg(
            {"metablocking": metablocking} if metablocking else None
        )
        if mb_on:
            payload = f"{payload}||mb:{mb_mode}:{mb_k}:{mb_max}"
        digest = hashlib.sha256(payload.encode()).hexdigest()
        return digest[:hash_len] if hash_len > 0 else digest
    finally:
        for v in tvs:
            with contextlib.suppress(Exception):
                con.unregister(v)


def get_blocking_cache_dir(base_dir: Path | str, blocking_hash: str) -> Path:
    b = Path(base_dir).resolve()
    return (b if b.name == "pairs" else b / "pairs") / blocking_hash / "blocked"


def get_scored_cache_dir(base_dir: Path | str, blocking_hash: str, model_version: str | int = "v1") -> Path:
    b, vs = (
        Path(base_dir).resolve(),
        (str(model_version) if str(model_version).startswith("v") else f"v{model_version}"),
    )
    return (b if b.name == "pairs" else b / "pairs") / blocking_hash / "scored" / vs


def _cached_block_files(
    ctx: JobContext | None, is_1d: bool, tot_r: int, skey: str, ckey: str, target: Path, parts: list[Path]
) -> list[Path] | None:
    if ctx is None:
        return None
    ctx.check_cancelled()
    if not (ctx.is_checkpoint_done("block_slice", skey) if tot_r == 1 else ctx.is_checkpoint_done("block", ckey)):
        return None
    has_parts = bool(parts and all(p.is_file() and p.stat().st_size > 0 for p in parts))
    t_ok = target.is_file() and target.stat().st_size > 0 and su.is_valid_parquet(target)
    return parts if (is_1d and has_parts) else ([target] if t_ok else (parts if has_parts else None))


@dataclass
class _PartitionWriterState:
    out_path: Path
    slice_idx: int | str
    psize: int
    schema: Any
    pfiles: list[Path]
    writer: pq.ParquetWriter | None = None
    pt: Path | None = None
    pp: Path | None = None
    part_idx: int = 0
    written: int = 0

    def write_slice(self, batch: Any) -> None:
        if self.writer is None:
            self.part_idx += 1
            self.written = 0
            self.pp = self.out_path / f"blocked_slice_{self.slice_idx}_part_{self.part_idx}.parquet"
            self.pt = (
                self.out_path
                / f"blocked_slice_{self.slice_idx}_part_{self.part_idx}.tmp_{uuid.uuid4().hex[:8]}.parquet"
            )
            self.writer = pq.ParquetWriter(self.pt, self.schema, compression="ZSTD")
        self.writer.write_batch(batch, row_group_size=122880)
        self.written += int(batch.num_rows)
        if self.written >= self.psize:
            self.flush()

    def flush(self) -> None:
        if self.writer is None or self.pt is None or self.pp is None:
            return
        self.writer.close()
        self.writer = None
        su.replace_atomic(self.pt, self.pp)
        self.pfiles.append(self.pp)
        self.pt = self.pp = None

    def abort(self, target: Path) -> None:
        if self.writer is not None:
            with contextlib.suppress(Exception):
                self.writer.close()
            self.writer = None
        for f in [self.pt, *self.pfiles, target] if self.pt is not None else [*self.pfiles, target]:
            with contextlib.suppress(OSError):
                f.unlink(missing_ok=True)


def _write_slice_partitions(
    target: Path, out_path: Path, slice_idx: int | str, psize: int, ctx: JobContext | None
) -> list[Path]:
    pfiles: list[Path] = []
    state: _PartitionWriterState | None = None
    batch_cap = max(1, min(psize, PARTITION_ARROW_BATCH_SIZE))
    try:
        with pq.ParquetFile(target) as pf:
            state = _PartitionWriterState(out_path, slice_idx, psize, pf.schema_arrow, pfiles)
            for batch in pf.iter_batches(batch_size=batch_cap):
                offset = 0
                while offset < batch.num_rows:
                    if ctx is not None:
                        ctx.check_cancelled()
                    take = min(batch.num_rows - offset, psize - (state.written if state.writer is not None else 0))
                    state.write_slice(batch.slice(offset, take))
                    offset += take
            state.flush()
    except Exception:
        if state is not None:
            state.abort(target)
        else:
            with contextlib.suppress(OSError):
                target.unlink(missing_ok=True)
        raise
    with contextlib.suppress(OSError):
        target.unlink(missing_ok=True)
    return pfiles


def _block_grid(
    num_chunks: int, left_chunk: tuple[int, int] | None, right_chunk: tuple[int, int] | None
) -> tuple[list[tuple[int, int, int, int]], bool]:
    tot = max(1, num_chunks)
    if left_chunk and right_chunk:
        return [(left_chunk[0], left_chunk[1], right_chunk[0], right_chunk[1])], False
    if left_chunk:
        return [(left_chunk[0], left_chunk[1], 1, 1)], False
    return [(i, tot, 1, 1) for i in range(1, tot + 1)], True


def _record_block_slice_ckpt(
    ctx: JobContext | None, tot_r: int, skey: str, ckey: str, path: Path, rows: int, dur: int
) -> None:
    if ctx is None:
        return
    if tot_r == 1:
        ctx.record_checkpoint("block_slice", skey, str(path), rows, dur)
    ctx.record_checkpoint("block", ckey, str(path), rows, dur)


def _report_stage_progress(
    ctx: JobContext | None, done: int, total: int, lo: int, hi: int, *, rows_out: int | None = None
) -> None:
    if ctx is None or total <= 0:
        return
    units = lo + round((hi - lo) * min(1.0, max(0.0, done / total)))
    ctx.report_progress(units, _PROGRESS_TOTAL, rows_out=rows_out)


def _clean_stale_slice_parts(out_path: Path, slice_tag: str, raw_parts: Sequence[Path]) -> None:
    for stale_p in (*raw_parts, *out_path.glob(f"blocked_slice_{slice_tag}_part_*.tmp_*")):
        if stale_p.is_file():
            with contextlib.suppress(OSError):
                stale_p.unlink(missing_ok=True)


def _block_single_slice(
    out_path: Path,
    slice_tup: tuple[int, int, int, int],
    is_1d: bool,
    psize: int,
    linker: Linker,
    ctx: JobContext | None,
    *,
    slice_pos: int = 1,
    total_slices: int = 1,
) -> list[Path]:
    i, tot_l, j, tot_r = slice_tup
    ckey = f"{i}_{j}"
    skey = f"slice_{i}_of_{tot_l}"
    slice_tag = str(i) if tot_r == 1 else f"{i}_{j}"
    target = out_path / f"blocked_{i}_{j}.parquet"
    raw_parts = list(out_path.glob(f"blocked_slice_{slice_tag}_part_*.parquet"))
    parts = sorted(_valid_parquet_files(raw_parts), key=_part_sort_key)
    if (cached := _cached_block_files(ctx, is_1d, tot_r, skey, ckey, target, parts)) is not None:
        _report_stage_progress(ctx, slice_pos, total_slices, 100, 500)
        return cached
    _clean_stale_slice_parts(out_path, slice_tag, raw_parts)
    t0 = time.perf_counter()
    _sp.compute_blocked_pairs_for_chunk(
        linker=linker, left_chunk=(i, tot_l), right_chunk=(j, tot_r), output_path=target, overwrite=True
    )
    num_rows = pq.read_metadata(target).num_rows
    dur = int((time.perf_counter() - t0) * 1000)
    if num_rows > psize:
        pfiles = _write_slice_partitions(target, out_path, slice_tag, psize, ctx)
        _report_stage_progress(ctx, slice_pos, total_slices, 100, 500, rows_out=num_rows)
        _record_block_slice_ckpt(ctx, tot_r, skey, ckey, out_path, num_rows, dur)
        return pfiles
    if is_1d and target != (p1 := out_path / f"blocked_slice_{i}_part_1.parquet"):
        su.replace_atomic(target, p1)
        target = p1
    _report_stage_progress(ctx, slice_pos, total_slices, 100, 500, rows_out=num_rows)
    _record_block_slice_ckpt(ctx, tot_r, skey, ckey, target, num_rows, dur)
    return [target]


def block_pairs_chunked(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    output_dir: Path | str,
    num_chunks: int = 1,
    left_chunk: tuple[int, int] | None = None,
    right_chunk: tuple[int, int] | None = None,
    linker: Linker | None = None,
    ctx: JobContext | None = None,
    rules: Sequence[Any] | None = None,
    *,
    chunk_size: int | None = None,
) -> list[Path]:
    del con, table_name, rules
    if linker is None:
        raise ValueError("Splink Linker is required")
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    psize = max(1, int(chunk_size)) if chunk_size is not None else BLOCKING_PARTITION_SIZE
    grid, is_1d = _block_grid(num_chunks, left_chunk, right_chunk)
    total_slices = len(grid)
    chunk_files: list[Path] = []
    for slice_pos, slice_tup in enumerate(grid, start=1):
        chunk_files.extend(
            _block_single_slice(
                out_path, slice_tup, is_1d, psize, linker, ctx, slice_pos=slice_pos, total_slices=total_slices
            )
        )
    return chunk_files


def _resolve_blocked_inputs(blocked_dir: Path | str, blocked_files: Sequence[Path | str] | None) -> list[Path]:
    if blocked_files is not None:
        return [p for f in blocked_files if (p := Path(f).resolve()).is_file() and su.is_valid_parquet(p)]
    bi = Path(blocked_dir).resolve()
    if bi.is_file():
        return [bi]
    return sorted(_valid_parquet_files(bi.glob("*.parquet")), key=_part_sort_key)


def _is_score_chunk_cached(ctx: JobContext | None, target: Path, ckey: str, b_path: Path) -> bool:
    if ctx is None:
        return False
    ctx.check_cancelled()
    done = ctx.is_checkpoint_done("score_chunk", target.name) or ctx.is_checkpoint_done("score", ckey)
    if not (done and target.is_file()):
        return False
    t_stat = target.stat()
    return t_stat.st_size > 0 and t_stat.st_mtime_ns >= b_path.stat().st_mtime_ns and su.is_valid_parquet(target)


def score_pairs_chunked(
    con: duckdb.DuckDBPyConnection,
    blocked_dir: Path | str,
    output_dir: Path | str,
    linker: Linker | None = None,
    threshold_match_weight: float = -8.0,
    ctx: JobContext | None = None,
    *,
    blocked_files: Sequence[Path | str] | None = None,
) -> list[Path]:
    del con
    if linker is None:
        raise ValueError("Splink Linker is required")
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    resolved = _resolve_blocked_inputs(blocked_dir, blocked_files)
    if not resolved:
        _report_stage_progress(ctx, 1, 1, 500, 900)
        return []
    total_chunks = len(resolved)
    scored: list[Path] = []
    for idx, b_path in enumerate(resolved, start=1):
        ckey = b_path.stem.removeprefix("blocked_")
        target = out_path / f"scored_{ckey}.parquet"
        if _is_score_chunk_cached(ctx, target, ckey, b_path):
            _report_stage_progress(ctx, idx, total_chunks, 500, 900)
            scored.append(target)
            continue
        t0 = time.perf_counter()
        _sp.score_blocked_pairs_chunk(
            linker=linker,
            blocked_pairs_path=b_path,
            output_path=target,
            threshold_match_weight=threshold_match_weight,
            retain_matching_columns=False,
            retain_intermediate_calculation_columns=False,
            overwrite=True,
        )
        if ctx is not None:
            nr = pq.read_metadata(target).num_rows
            dur = int((time.perf_counter() - t0) * 1000)
            _report_stage_progress(ctx, idx, total_chunks, 500, 900, rows_out=nr)
            ctx.record_checkpoint("score_chunk", target.name, str(target), nr, dur)
            ctx.record_checkpoint("score", ckey, str(target), nr, dur)
        scored.append(target)
    return scored


def _resolve_predict_model(ctx: JobContext, params: dict[str, Any]) -> tuple[ModelVersion | None, str, float, float]:
    raw_ver = params.get("model_version")
    req_ver = str(raw_ver).strip() if raw_ver is not None else None
    mode = str(params.get("mode", "pool")).lower()
    if req_ver == "":
        raise FuseProblemError(
            status_code=400,
            detail="Invalid empty model_version parameter.",
            code="INVALID_MODEL_VERSION",
            remediation="Provide a non-empty model_version string or omit it to use the active model.",
        )
    req_canon = canonical_model_version_id(req_ver) if req_ver is not None else None
    mv: ModelVersion | None = ctx.store.get_active_or_latest_model(req_ver)
    if mv is None:
        raise FuseProblemError(
            status_code=404,
            detail=f"Model version '{req_ver}' not found."
            if req_ver
            else "No trained model version exists in the project.",
            code="MODEL_NOT_FOUND",
            remediation="Train a model first via POST /api/v1/train/em or ensure a model version is applied.",
        )
    mver = canonical_model_version_id(mv.version) if mv.version else (req_canon or "v1")
    tval = params["threshold"] if params.get("threshold") is not None else params.get("threshold_match_weight")
    center = float(tval) if tval is not None else float(mv.threshold_weight or 0.0)
    floor = (
        float(params["score_floor"])
        if params.get("score_floor") is not None
        else (min(-8.0, center - 6.0) if mode == "pool" else min(-4.0, center - 6.0))
    )
    return mv, mver, center, floor


def _resolve_predict_rules(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any], tbls: list[str]) -> list[Any]:
    rules = [b for r in (cfg.get("blocking") or []) for b in bc.expand_blocking_rule(r)]
    if not (filtered := bc.filter_rules_for_tables(con, tbls, rules)):
        raise ValueError("Blocking rules are required for prediction")
    return filtered


def _pool_link_type_matches(pool_path: Path, expected_link_type: str | None, *, seed: int | None = None) -> bool:
    if expected_link_type is None and seed is None:
        return True
    meta_path = pool_path.with_suffix(".link_type")
    if not meta_path.is_file():
        return False
    with contextlib.suppress(OSError, ValueError):
        lt_raw, sep, seed_raw = meta_path.read_text(encoding="utf-8").strip().partition("|")
        stored_seed = int(seed_raw) if sep else 42
        lt_ok = expected_link_type is None or su.normalize_link_mode(lt_raw) == su.normalize_link_mode(
            expected_link_type
        )
        seed_ok = seed is None or stored_seed == su.resolve_project_seed(override_seed=seed)
        return lt_ok and seed_ok
    return False


_SCORED_FLOOR_SIDECAR = ".score_floor"
_DEFAULT_FULL_SCORE_FLOOR = -4.0


def _invalidate_stale_scored_floor(scored_dir: Path, new_floor: float) -> None:
    if (prev := read_scored_floor(scored_dir)) is not None and prev < new_floor:
        with contextlib.suppress(OSError):
            (scored_dir / _SCORED_FLOOR_SIDECAR).unlink(missing_ok=True)


def write_scored_floor(scored_dir: Path, score_floor: float) -> None:
    sidecar = scored_dir / _SCORED_FLOOR_SIDECAR
    tmp = sidecar.with_name(f".{sidecar.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(f"{float(score_floor)!r}", encoding="utf-8")
        su.replace_atomic(tmp, sidecar)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def read_scored_floor(scored_dir: Path) -> float | None:
    sidecar = scored_dir / _SCORED_FLOOR_SIDECAR
    if not sidecar.is_file():
        return None
    with contextlib.suppress(OSError, ValueError):
        val = float(sidecar.read_text(encoding="utf-8").strip())
        return val if math.isfinite(val) else None
    return None


def scored_files_cover_cutpoint(sfiles: Sequence[Path], min_cutpoint: float) -> bool:
    if not sfiles:
        return False
    stored = read_scored_floor(Path(sfiles[0]).resolve().parent)
    effective_floor = _DEFAULT_FULL_SCORE_FLOOR if stored is None else stored
    return effective_floor <= float(min_cutpoint) + 1e-12


def write_pool_link_type(pool_path: Path, link_type: str, seed: int = 42) -> None:
    eff_seed = su.resolve_project_seed(override_seed=seed)
    sidecar = pool_path.with_suffix(".link_type")
    tmp = sidecar.with_name(f".{sidecar.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(f"{su.normalize_link_mode(link_type)}|{eff_seed}", encoding="utf-8")
        su.replace_atomic(tmp, sidecar)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


_write_pool_link_type = write_pool_link_type


def _find_prior_pool(
    pool_dir: Path,
    mv: ModelVersion | None,
    current_pfile: Path,
    *,
    link_type: str | None = None,
    seed: int | None = None,
) -> Path | None:
    if not pool_dir.is_dir():
        return None
    if mv is not None and mv.parent_version:
        pc = canonical_model_version_id(mv.parent_version)
        for name in (f"review_pool_{pc}.parquet", f"review_pool_{mv.parent_version}.parquet"):
            if (
                (cand := pool_dir / name).is_file()
                and su.is_valid_parquet(cand)
                and _pool_link_type_matches(cand, link_type, seed=seed)
            ):
                return cand
    pools = sorted(
        (
            p
            for p in pool_dir.glob("review_pool_*.parquet")
            if p.is_file() and su.is_valid_parquet(p) and _pool_link_type_matches(p, link_type, seed=seed)
        ),
        key=lambda p: (int(m.group(1)) if (m := re.search(r"(\d+)$", p.stem)) else 0, p.name),
    )
    other = [p for p in pools if p.resolve() != current_pfile.resolve()]
    return other[-1] if other else (pools[-1] if pools else None)


def _build_predict_settings(
    con: duckdb.DuckDBPyConnection,
    mv: ModelVersion | None,
    cfg: dict[str, Any],
    first_tbl: str,
    link_mode: str,
    rules: list[Any],
    *,
    source_name: str | None = None,
    num_tables: int | None = None,
) -> dict[str, Any]:
    sdict: dict[str, Any] = dict(mv.settings_json) if (mv and mv.settings_json) else {}
    sdict.pop("__fuse_splink_version", None)
    if not sdict.get("comparisons"):
        if not (comps := list(cfg.get("comparisons") or [])):
            raise ValueError("Comparisons are required for prediction")
        sdict["comparisons"] = comps
    nt = (
        (1 if su.normalize_link_mode(link_mode) in ("dedupe", "dedupe_only") else 2)
        if num_tables is None
        else num_tables
    )
    if nt < 2:
        sdict["link_type"] = "dedupe_only"
    elif su.normalize_link_mode(stored_lt := sdict.get("link_type")) in ("dedupe", "dedupe_only"):
        sdict["link_type"] = (
            su.resolve_link_type(cfg, nt)
            if cfg.get("link_mode") is not None
            else su.resolve_link_type({"link_mode": link_mode}, nt)
        )
    else:
        sdict["link_type"] = su.resolve_link_type({"link_mode": stored_lt or cfg.get("link_mode", "dedupe_only")}, nt)
    if not sdict.get("unique_id_column_name"):
        sdict["unique_id_column_name"] = su.resolve_unique_id_col(con, first_tbl, cfg=cfg, source_name=source_name)
    sdict["blocking_rules_to_generate_predictions"] = rules
    sdict["retain_matching_columns"] = False
    sdict["retain_intermediate_calculation_columns"] = False
    return sdict


def _cleanup_predict_cursor(
    con: duckdb.DuckDBPyConnection, linker: Linker | None, temp_views: Sequence[str] = ()
) -> None:
    if linker is not None:
        if isinstance(itd := getattr(linker, "_input_tables_dict", None), dict):
            with contextlib.suppress(Exception):
                drop_sdfs(*itd.values(), force=True, evict_linker=linker)
        with contextlib.suppress(Exception):
            drop_created_tables(getattr(con, "_raw", con), linker)
    drop_temp_views(getattr(con, "_raw", con), temp_views)
    with contextlib.suppress(Exception):
        con.close()


def _sync_model_blocking_hash(ctx: JobContext, mv: ModelVersion | None, bhash: str) -> None:
    if mv is None or not mv.version or mv.blocking_hash == bhash:
        return
    mv.blocking_hash = bhash
    if hasattr(ctx.store, "uow") or hasattr(ctx.store, "get_sqlite_session"):

        @retriable_uow()
        def _save() -> None:
            cm = ctx.store.uow if hasattr(ctx.store, "uow") else ctx.store.get_sqlite_session
            with cm() as s:
                if (row := s.get(ModelVersion, mv.version)) is not None:
                    row.blocking_hash = bhash
                    s.add(row)

        _save()


def _sync_active_blocking_hash(ctx: JobContext, bhash: str) -> dict[str, Any]:
    def _apply(cfg: dict[str, Any]) -> dict[str, Any]:
        cfg["active_blocking_hash"] = bhash
        return dict(cfg)

    cfg: dict[str, Any] = dict(ctx.store.update_config(_apply))
    ctx.store.hydrate_views()
    return cfg


def _restore_scored_pairs_count(ctx: JobContext, base_dir: Path, bhash: str, cfg: dict[str, Any]) -> None:
    if ctx.store.in_memory:
        return
    if not (scored_base := base_dir / "pairs" / bhash / "scored").is_dir():
        ctx.store.clear_table_counts("scored_pairs")
        return
    by_ver, last_files, has_v, av = dict[str, list[Path]](), list[Path](), False, _active_ver(cfg)
    for vd in sorted((p for p in scored_base.iterdir() if p.is_dir()), key=_ver_key):
        if vf := _valid_parquet_files(sorted(vd.glob("*.parquet"))):
            by_ver[vd.name] = by_ver[canonical_model_version_id(vd.name)] = last_files = vf
            if (d := vd.name.removeprefix("v")).isascii() and d.isdigit():
                has_v = True
                by_ver.setdefault(f"v{int(d)}", vf)
                by_ver.setdefault(f"v{int(d):04d}", vf)
    chosen = by_ver.get(av) if av else None
    if not chosen and (not av or not has_v):
        chosen = last_files
    if chosen:
        ctx.store.set_table_count("scored_pairs", sum(pq.read_metadata(f).num_rows for f in chosen))
    else:
        ctx.store.clear_table_counts("scored_pairs")


def _create_predict_linker(
    con: duckdb.DuckDBPyConnection, aligned_tables: Mapping[str, str], sdict: dict[str, Any], temp_dir: Path, store: Any
) -> Linker:
    linker = create_splink_linker(
        con=con, input_tables=aligned_tables, settings=sdict, temp_dir=temp_dir, validate_settings=False
    )
    with contextlib.suppress(Exception):
        cache_dir = None if getattr(store, "in_memory", False) else getattr(store, "cache_dir", None)
        _tf.materialize_tf_tables(con, linker, list(aligned_tables.values()), cache_dir=cache_dir, force=False)
    return linker


def _resolve_predict_base_dir(store: Any) -> tuple[Path, Path]:
    if not store.in_memory:
        return store.project_dir, store.temp_dir
    if not hasattr(store, "_in_memory_base_dir"):
        store._in_memory_base_dir = Path(tempfile.mkdtemp(prefix="fused_pairs_"))
    base_dir = store._in_memory_base_dir
    return base_dir, base_dir / "temp"


def _resolve_num_chunks(
    con: duckdb.DuckDBPyConnection,
    ctx: JobContext,
    params: dict[str, Any],
    tbl_map: dict[str, str],
    rules: list[Any],
    base_dir: Path,
    link_mode: str,
) -> int:
    if (rf := params.get("sample_fraction")) is not None:
        sfrac = float(rf)
    else:
        tot_r = sum(su.count_table_rows(con, t, ctx.store) for t in tbl_map.values())
        sfrac = 1.0 if tot_r <= 100_000 else (0.20 if tot_r <= 1_000_000 else 0.05)
    est = estimate_predict_resources(
        con=con,
        input_tables=tbl_map,
        rules=rules,
        sample_fraction=sfrac,
        project_dir=None if ctx.store.in_memory else base_dir,
        raise_if_insufficient=True,
        store=ctx.store,
        link_type=link_mode,
    )
    with contextlib.suppress(Exception):
        ctx.store.apply_governor_limits(con, estimated_spill_bytes=est.projected_disk_bytes)
    ctx.check_cancelled()
    if (rc := params.get("num_chunks")) is not None:
        return max(1, int(rc))
    try:
        mem = int(ctx.store.governor.calculate_duckdb_memory_limit())
    except Exception:
        mem = 512 * 1024**2
    pairs_per_slice = max(BLOCKING_PARTITION_SIZE, min(10_000_000, mem // 128))
    return max(1, min(MAX_AUTO_BLOCK_SLICES, math.ceil(max(1, est.estimated_pairs) / pairs_per_slice)))


def _prune_stale_pair_files(bdir: Path, bfiles: list[Path], sdir: Path, sfiles: list[Path]) -> None:
    for d, active in ((bdir, bfiles), (sdir, sfiles)):
        if not d.is_dir():
            continue
        keep = {p.resolve() for p in active}
        for stale in (f for f in d.glob("*.parquet") if f.is_file() and f.resolve() not in keep):
            with contextlib.suppress(OSError):
                stale.unlink(missing_ok=True)


def _finalize_review_pool(
    con: duckdb.DuckDBPyConnection,
    ctx: JobContext,
    cfg: dict[str, Any],
    params: dict[str, Any],
    sfiles: list[Path],
    pfile: Path,
    center: float,
    pool_size: int,
    eff_link_type: str,
    sdict: dict[str, Any],
    mode: str,
) -> None:
    try:
        ctx.check_cancelled()
        ctx.report_progress(920, _PROGRESS_TOTAL, eta_s=2)
        seed = su.resolve_project_seed(cfg, params.get("seed"))
        su.apply_deterministic_seed(con, seed)
        is_multi = su.normalize_link_mode(eff_link_type) not in ("dedupe", "dedupe_only")
        pref_uid = sdict.get("unique_id_column_name")
        generate_review_pool(
            con,
            sfiles,
            pfile,
            threshold_weight=center,
            pool_size=pool_size,
            seed=seed,
            preferred_uid=pref_uid,
            multi_source=is_multi,
        )
        pool_rows = pq.read_metadata(pfile).num_rows
        if pool_rows == 0 and any(pq.read_metadata(sf).num_rows > 0 for sf in sfiles):
            generate_review_pool(
                con,
                sfiles,
                pfile,
                threshold_weight=center,
                pool_size=pool_size,
                boundary_width=1e9,
                seed=seed,
                preferred_uid=pref_uid,
                multi_source=is_multi,
            )
            pool_rows = pq.read_metadata(pfile).num_rows
        _write_pool_link_type(pfile, eff_link_type, seed=seed)
        ctx.record_checkpoint("pool", "0_0", str(pfile), pool_rows, 0)
    except Exception as exc:
        if (
            mode == "pool"
            or type(exc).__name__ in ("JobCancelledException", "InterruptException")
            or ctx.is_cancelled()
        ):
            raise


def _run_pool_rescore_fast_path(
    con: duckdb.DuckDBPyConnection,
    ctx: JobContext,
    mv: ModelVersion | None,
    cfg: dict[str, Any],
    base_dir: Path,
    bhash: str,
    prev_pool: Path,
    pfile: Path,
    eff_link_type: str,
    linker: Linker,
    *,
    seed: int = 42,
) -> None:
    ctx.check_cancelled()
    ctx.report_progress(500, _PROGRESS_TOTAL, eta_s=2)
    _sp.score_pool_pairs(linker, prev_pool, pfile, threshold_match_weight=None, overwrite=True)
    _write_pool_link_type(pfile, eff_link_type, seed=seed)
    ctx.record_checkpoint("pool", "0_0", str(pfile), pq.read_metadata(pfile).num_rows, 0)
    _sync_model_blocking_hash(ctx, mv, bhash)
    if str(cfg.get("active_blocking_hash") or "").strip() != bhash:
        _restore_scored_pairs_count(ctx, base_dir, bhash, _sync_active_blocking_hash(ctx, bhash))
    ctx.report_progress(_PROGRESS_TOTAL, _PROGRESS_TOTAL, eta_s=0)


def _mb_union_select(con: Any, alias: str, tbl: str) -> str:
    cols = [c for c in su.describe_cols(con, tbl) if c.lower() != "source_dataset"]
    proj = ", ".join(su.escape_identifier(c) for c in cols)
    sel = f"{su.sql_str(alias)} AS source_dataset" + (f", {proj}" if proj else "")
    return f"SELECT {sel} FROM {su.escape_identifier(tbl)}"  # noqa: S608


def _prepare_metablocking_input(
    con: duckdb.DuckDBPyConnection, aligned_tables: Mapping[str, str], temp_views: list[str]
) -> tuple[str, str | None]:
    if len(aligned_tables) == 1:
        return next(iter(aligned_tables.values())), None
    vn = f"_fuse_mb_in_{uuid.uuid4().hex[:8]}"
    parts = [_mb_union_select(con, alias, tbl) for alias, tbl in aligned_tables.items()]
    con.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(vn)} AS {' UNION ALL BY NAME '.join(parts)}")
    temp_views.append(vn)
    return vn, "source_dataset"


def _mb_filter_mode(cols: Sequence[str], *, has_src: bool) -> str:
    if not has_src:
        return "uid"
    col_map = {c.lower(): c for c in cols}
    if col_map.get("source_dataset_l") and col_map.get("source_dataset_r"):
        return "src_uid"
    if col_map.get("join_key_l") and col_map.get("join_key_r"):
        return "join_key"
    return "uid"


def _symmetrized_mb_select_sql(mb_table: str, mode: str) -> str:
    q_mb = su.escape_identifier(mb_table)
    if mode == "src_uid":
        return (
            f"SELECT CAST(source_dataset_l AS VARCHAR) AS sl, CAST(unique_id_l AS VARCHAR) AS ul, CAST(source_dataset_r AS VARCHAR) AS sr, CAST(unique_id_r AS VARCHAR) AS ur FROM {q_mb} "  # noqa: S608
            f"UNION "
            f"SELECT CAST(source_dataset_r AS VARCHAR) AS sl, CAST(unique_id_r AS VARCHAR) AS ul, CAST(source_dataset_l AS VARCHAR) AS sr, CAST(unique_id_l AS VARCHAR) AS ur FROM {q_mb}"
        )
    if mode == "join_key":
        return (
            f"SELECT CAST(source_dataset_l AS VARCHAR) || '-__-' || CAST(unique_id_l AS VARCHAR) AS jk_l, "  # noqa: S608
            f"CAST(source_dataset_r AS VARCHAR) || '-__-' || CAST(unique_id_r AS VARCHAR) AS jk_r FROM {q_mb} "
            f"UNION "
            f"SELECT CAST(source_dataset_r AS VARCHAR) || '-__-' || CAST(unique_id_r AS VARCHAR) AS jk_l, "
            f"CAST(source_dataset_l AS VARCHAR) || '-__-' || CAST(unique_id_l AS VARCHAR) AS jk_r FROM {q_mb}"
        )
    return (
        f"SELECT CAST(unique_id_l AS VARCHAR) AS ul, CAST(unique_id_r AS VARCHAR) AS ur FROM {q_mb} "  # noqa: S608
        f"UNION "
        f"SELECT CAST(unique_id_r AS VARCHAR) AS ul, CAST(unique_id_l AS VARCHAR) AS ur FROM {q_mb}"
    )


def _mb_join_predicate(cols: Sequence[str], *, preferred_uid: str | None, mode: str) -> str:
    col_map = {c.lower(): c for c in cols}
    if mode == "join_key":
        q_jkl, q_jkr = su.escape_identifier(col_map["join_key_l"]), su.escape_identifier(col_map["join_key_r"])
        return f"CAST(b.{q_jkl} AS VARCHAR) = m.jk_l AND CAST(b.{q_jkr} AS VARCHAR) = m.jk_r"
    uid_l = su.resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    uid_r = su.resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    q_ul, q_ur = su.escape_identifier(uid_l), su.escape_identifier(uid_r)
    if mode == "src_uid":
        q_sl, q_sr = (
            su.escape_identifier(col_map["source_dataset_l"]),
            su.escape_identifier(col_map["source_dataset_r"]),
        )
        return f"CAST(b.{q_sl} AS VARCHAR) = m.sl AND CAST(b.{q_ul} AS VARCHAR) = m.ul AND CAST(b.{q_sr} AS VARCHAR) = m.sr AND CAST(b.{q_ur} AS VARCHAR) = m.ur"
    return f"CAST(b.{q_ul} AS VARCHAR) = m.ul AND CAST(b.{q_ur} AS VARCHAR) = m.ur"


def build_metablocking_filter_sql(
    bf: Path, mb_table: str, cols: Sequence[str], *, preferred_uid: str | None, has_src: bool, symmetrized: bool = False
) -> str:
    """Build a spillable HASH_JOIN SQL query filtering blocked parquet pairs against mb_table."""
    mode = _mb_filter_mode(cols, has_src=has_src)
    b_proj = ", ".join(f"b.{su.escape_identifier(c)}" for c in cols)
    m_ref = su.escape_identifier(mb_table) if symmetrized else "_mb_pairs"
    cte = "" if symmetrized else f"WITH _mb_pairs AS ({_symmetrized_mb_select_sql(mb_table, mode)}) "
    join_on = _mb_join_predicate(cols, preferred_uid=preferred_uid, mode=mode)
    return f"{cte}SELECT {b_proj} FROM read_parquet({su.sql_str(bf)}) AS b INNER JOIN {m_ref} AS m ON {join_on}"  # noqa: S608


def _is_metablock_chunk_cached(ctx: JobContext | None, target: Path, raw_path: Path) -> bool:
    if ctx is None:
        return False
    ctx.check_cancelled()
    if not (ctx.is_checkpoint_done("metablock_chunk", target.name) and target.is_file()):
        return False
    t_stat = target.stat()
    return t_stat.st_size > 0 and t_stat.st_mtime_ns >= raw_path.stat().st_mtime_ns and su.is_valid_parquet(target)


def _copy_passthrough_blocked_files(pairs: Sequence[tuple[Path, Path]], ctx: JobContext | None) -> list[Path]:
    out: list[Path] = []
    for rf, tf in pairs:
        if rf.resolve() == tf.resolve():
            out.append(tf)
            continue
        if _is_metablock_chunk_cached(ctx, tf, rf):
            out.append(tf)
            continue
        if ctx is not None:
            ctx.check_cancelled()
        t0 = time.perf_counter()
        tf.parent.mkdir(parents=True, exist_ok=True)
        tmp = tf.with_name(f".{tf.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            shutil.copy2(rf, tmp)
            su.replace_atomic(tmp, tf)
        except Exception:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
        if ctx is not None:
            ctx.record_checkpoint(
                "metablock_chunk",
                tf.name,
                str(tf),
                pq.read_metadata(tf).num_rows,
                int((time.perf_counter() - t0) * 1000),
            )
        out.append(tf)
    return out


def _get_or_materialize_sym_mb(
    con: duckdb.DuckDBPyConnection, mb_tbl: str, mode: str, sym_tables: dict[str, str]
) -> str:
    if mode not in sym_tables:
        sym_name = f"_fuse_mb_sym_{mode}_{uuid.uuid4().hex[:8]}"
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(sym_name)} AS {_symmetrized_mb_select_sql(mb_tbl, mode)}"
        )
        sym_tables[mode] = sym_name
    return sym_tables[mode]


def _filter_pending_mb_chunks(
    con: duckdb.DuckDBPyConnection,
    pending: Sequence[tuple[Path, Path]],
    mb_tbl: str,
    sym_tables: dict[str, str],
    *,
    uid_col: str,
    has_src: bool,
    record_ckpt: bool,
    ctx: JobContext | None,
) -> None:
    for rf, tf in pending:
        if ctx is not None:
            ctx.check_cancelled()
        t0 = time.perf_counter()
        cols = list(pq.read_schema(rf).names)
        mode = _mb_filter_mode(cols, has_src=has_src)
        sym_tbl = _get_or_materialize_sym_mb(con, mb_tbl, mode, sym_tables)
        q = build_metablocking_filter_sql(rf, sym_tbl, cols, preferred_uid=uid_col, has_src=has_src, symmetrized=True)
        tf.parent.mkdir(parents=True, exist_ok=True)
        su.copy_parquet_atomic(con, q, tf)
        if record_ckpt and ctx is not None:
            ctx.record_checkpoint(
                "metablock_chunk",
                tf.name,
                str(tf),
                pq.read_metadata(tf).num_rows,
                int((time.perf_counter() - t0) * 1000),
            )


def _mb_link_type_for_predict(src_col: str | None, link_type: str) -> bc.MetaBlockingLinkType:
    if src_col is None:
        return "dedupe_only"
    if link_type == "link_only":
        return "link_only"
    return "link_and_dedupe" if link_type == "link_and_dedupe" else "dedupe_only"


def _resolve_mb_pending(
    bfiles: Sequence[Path], out_dir: Path | None, ctx: JobContext | None
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    pairs = [(rf, (out_dir / rf.name) if out_dir is not None else rf) for rf in bfiles]
    if out_dir is None:
        return pairs, list(pairs)
    return pairs, [(rf, tf) for rf, tf in pairs if not _is_metablock_chunk_cached(ctx, tf, rf)]


def apply_metablocking_to_blocked_files(
    con: duckdb.DuckDBPyConnection,
    aligned_tables: Mapping[str, str],
    rules: Sequence[Any],
    bfiles: list[Path],
    *,
    uid_col: str,
    link_type: str,
    mode: bc.MetaBlockingMode = "arcs_rcnp",
    k: int = 15,
    max_block_size: int = 400,
    output_dir: Path | None = None,
    ctx: JobContext | None = None,
) -> list[Path]:
    """Optionally prune blocked candidate-pair parquet files using DuckDB meta-blocking."""
    out_dir = Path(output_dir).resolve() if output_dir is not None else None
    pairs, pending = _resolve_mb_pending(bfiles, out_dir, ctx)
    if not bfiles or not aligned_tables or bc.has_array_explode_rules(rules):
        return _copy_passthrough_blocked_files(pairs, ctx) if out_dir is not None else bfiles
    if ctx is not None:
        ctx.check_cancelled()
    if not pending:
        return [tf for _, tf in pairs]
    mb_views: list[str] = []
    sym_tables: dict[str, str] = {}
    mb_tbl: str | None = None
    try:
        in_tbl, src_col = _prepare_metablocking_input(con, aligned_tables, mb_views)
        block_cols, exact_rules = bc.split_metablocking_rules(con, in_tbl, rules)
        if not block_cols and not exact_rules:
            return _copy_passthrough_blocked_files(pairs, ctx) if out_dir is not None else bfiles
        mb_lt = _mb_link_type_for_predict(src_col, link_type)
        mb_res = bc.prune_candidate_pairs_metablocking(
            con,
            in_tbl,
            block_cols,
            unique_id_col=uid_col,
            source_dataset_col=src_col,
            link_type=mb_lt,
            mode=mode,
            k=k,
            max_block_size=max_block_size,
            exact_key_rules=exact_rules or None,
        )
        mb_tbl = mb_res.output_table
        _filter_pending_mb_chunks(
            con,
            pending,
            mb_tbl,
            sym_tables,
            uid_col=uid_col,
            has_src=src_col is not None,
            record_ckpt=out_dir is not None,
            ctx=ctx,
        )
        return [tf for _, tf in pairs]
    finally:
        for sym_tbl in sym_tables.values():
            su.drop_rel(con, sym_tbl)
        if mb_tbl is not None:
            su.drop_rel(con, mb_tbl)
        drop_temp_views(con, mb_views)


def _block_and_metablock(
    con: duckdb.DuckDBPyConnection,
    aligned_tables: Mapping[str, str],
    rules: Sequence[Any],
    bdir: Path,
    *,
    nchunks: int,
    linker: Linker,
    ctx: JobContext,
    partition_size: int,
    uid_col: str,
    eff_link_type: str,
    mb_cfg: tuple[bool, bc.MetaBlockingMode, int, int],
) -> list[Path]:
    use_mb = mb_cfg[0] and not bc.has_array_explode_rules(rules)
    raw_bdir = (bdir.parent / "blocked_raw") if use_mb else bdir
    raw_bfiles = block_pairs_chunked(
        con,
        next(iter(aligned_tables.values())),
        raw_bdir,
        num_chunks=nchunks,
        linker=linker,
        rules=rules,
        ctx=ctx,
        chunk_size=partition_size,
    )
    if not use_mb:
        return raw_bfiles
    return apply_metablocking_to_blocked_files(
        con,
        aligned_tables,
        rules,
        raw_bfiles,
        uid_col=uid_col,
        link_type=eff_link_type,
        mode=mb_cfg[1],
        k=mb_cfg[2],
        max_block_size=mb_cfg[3],
        output_dir=bdir,
        ctx=ctx,
    )


def _score_and_persist_chunks(
    con: duckdb.DuckDBPyConnection,
    bdir: Path,
    sdir: Path,
    bfiles: list[Path],
    *,
    linker: Linker,
    floor: float,
    ctx: JobContext,
) -> list[Path]:
    _invalidate_stale_scored_floor(sdir, floor)
    sfiles = score_pairs_chunked(
        con, bdir, sdir, linker=linker, threshold_match_weight=floor, ctx=ctx, blocked_files=bfiles
    )
    _prune_stale_pair_files(bdir, bfiles, sdir, sfiles)
    write_scored_floor(sdir, floor)
    return sfiles


def run_predict_job(ctx: JobContext) -> None:
    ctx.check_cancelled()
    con = ctx.get_duckdb_cursor()
    linker: Linker | None = None
    temp_views: list[str] = []
    try:
        params = ctx.params or {}
        mode, pool_size = str(params.get("mode", "pool")).lower(), int(params.get("pool_size") or 200_000)
        partition_size = max(1, int(cs)) if (cs := params.get("chunk_size")) is not None else BLOCKING_PARTITION_SIZE
        mv, mver, center, floor = _resolve_predict_model(ctx, params)
        ctx.report_progress(0, _PROGRESS_TOTAL, eta_s=10)
        ctx.check_cancelled()
        cfg = ctx.store.read_config()
        if not (tbl_map := su.resolve_input_tables(con, cfg)):
            raise ValueError("Input tables are required for prediction")
        first_src, first_tbl = next(iter(tbl_map.items()))
        rules = _resolve_predict_rules(con, cfg, list(tbl_map.values()))
        base_dir, temp_dir = _resolve_predict_base_dir(ctx.store)
        link_mode = su.resolve_link_type(cfg, len(tbl_map))
        sdict = _build_predict_settings(
            con, mv, cfg, first_tbl, link_mode, rules, source_name=first_src, num_tables=len(tbl_map)
        )
        aligned_tables = prepare_widened_multisource_views(
            con, tbl_map, temp_views, cfg=cfg, uid_col=sdict.get("unique_id_column_name")
        )
        if len(aligned_tables) < 2:
            sdict["link_type"] = "dedupe_only"
        eff_link_type = su.normalize_link_mode(sdict.get("link_type") or link_mode)
        mb_cfg = _resolve_metablocking_cfg(cfg, params)
        bhash = compute_blocking_hash(
            con,
            tbl_map,
            rules,
            link_type=eff_link_type,
            metablocking={"enabled": True, "method": mb_cfg[1], "k": mb_cfg[2], "max_block_size": mb_cfg[3]}
            if mb_cfg[0]
            else None,
        )
        pfile = base_dir / "pairs" / bhash / "pool" / f"review_pool_{mver}.parquet"
        eff_seed = su.resolve_project_seed(cfg, params.get("seed"))
        if (
            mode == "pool"
            and (prev_pool := _find_prior_pool(pfile.parent, mv, pfile, link_type=eff_link_type, seed=eff_seed))
            is not None
        ):
            linker = _create_predict_linker(con, aligned_tables, sdict, temp_dir, ctx.store)
            _run_pool_rescore_fast_path(
                con, ctx, mv, cfg, base_dir, bhash, prev_pool, pfile, eff_link_type, linker, seed=eff_seed
            )
            return
        nchunks = _resolve_num_chunks(con, ctx, params, tbl_map, rules, base_dir, eff_link_type)
        linker = _create_predict_linker(con, aligned_tables, sdict, temp_dir, ctx.store)
        bdir, sdir = get_blocking_cache_dir(base_dir, bhash), get_scored_cache_dir(base_dir, bhash, mver)
        ctx.check_cancelled()
        ctx.report_progress(100, _PROGRESS_TOTAL, eta_s=8)
        bfiles = _block_and_metablock(
            con,
            aligned_tables,
            rules,
            bdir,
            nchunks=nchunks,
            linker=linker,
            ctx=ctx,
            partition_size=partition_size,
            uid_col=str(sdict.get("unique_id_column_name") or "unique_id"),
            eff_link_type=eff_link_type,
            mb_cfg=mb_cfg,
        )
        ctx.check_cancelled()
        ctx.report_progress(500, _PROGRESS_TOTAL, eta_s=4)
        sfiles = _score_and_persist_chunks(con, bdir, sdir, bfiles, linker=linker, floor=floor, ctx=ctx)
        _sync_model_blocking_hash(ctx, mv, bhash)
        cfg = _sync_active_blocking_hash(ctx, bhash)
        if not ctx.store.in_memory:
            _restore_scored_pairs_count(ctx, base_dir, bhash, cfg)
        _finalize_review_pool(con, ctx, cfg, params, sfiles, pfile, center, pool_size, eff_link_type, sdict, mode)
        ctx.report_progress(_PROGRESS_TOTAL, _PROGRESS_TOTAL, eta_s=0)
    finally:
        _cleanup_predict_cursor(con, linker, temp_views=temp_views)
