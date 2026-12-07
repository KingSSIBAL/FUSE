"""Prediction resource preflight, blocking hashes, cache directories, and score-floor sidecars."""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import shutil
import sys
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.governor import DEFAULT_BYTES_PER_PAIR, DEFAULT_PAIRS_PER_SEC, _positive_finite_float

BLOCKING_PARTITION_SIZE: int = 2_000_000
PARTITION_ARROW_BATCH_SIZE: int = 250_000
MAX_AUTO_BLOCK_SLICES: int = 256
_PROGRESS_TOTAL: int = 1000
_SCORED_FLOOR_SIDECAR = ".score_floor"
_DEFAULT_FULL_SCORE_FLOOR = -4.0


def _pkg_attr(name: str, default: Any) -> Any:
    return getattr(sys.modules.get("fused_engine.predict"), name, default)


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


def _read_persisted_calibration(store: Any) -> Mapping[str, Any] | None:
    with contextlib.suppress(Exception):
        cfg = store.read_config() if hasattr(store, "read_config") else None
        if isinstance(cfg, Mapping) and isinstance(raw := cfg.get("calibration"), Mapping):
            return raw
    return None


def _resolve_predict_rates(store: Any) -> tuple[float, float]:
    if store is None:
        return DEFAULT_BYTES_PER_PAIR, DEFAULT_PAIRS_PER_SEC
    persisted = _read_persisted_calibration(store)
    gov = getattr(store, "governor", None)
    if gov is not None and hasattr(gov, "resolve_calibration_rates"):
        res: tuple[float, float] = gov.resolve_calibration_rates(persisted)
        return res
    bpp = _positive_finite_float(persisted.get("bytes_per_pair")) if persisted else None
    pps = _positive_finite_float(persisted.get("pairs_per_sec")) if persisted else None
    if (bpp is None or pps is None) and gov is not None and hasattr(gov, "calibrate_hardware"):
        with contextlib.suppress(Exception):
            cal = gov.calibrate_hardware()
            bpp = bpp if bpp is not None else _positive_finite_float(getattr(cal, "bytes_per_pair", None))
            pps = pps if pps is not None else _positive_finite_float(getattr(cal, "pairs_per_sec", None))
    return (bpp if bpp is not None else DEFAULT_BYTES_PER_PAIR, pps if pps is not None else DEFAULT_PAIRS_PER_SEC)


def estimate_predict_resources(
    con: duckdb.DuckDBPyConnection,
    input_tables: Mapping[str, str | duckdb.DuckDBPyRelation] | Sequence[str] | str,
    rules: list[str] | list[dict[str, Any]] | list[Any],
    sample_fraction: float = 0.05,
    project_dir: Path | str | None = None,
    disk_free_bytes: int | None = None,
    buffer_bytes: int = 2 * 1024**3,
    bytes_per_pair: int | float | None = None,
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
    cal_bpp, cal_pps = _resolve_predict_rates(store)
    eff_bpp = float(bytes_per_pair) if bytes_per_pair is not None else cal_bpp
    proj = int(est_pairs * eff_bpp)
    dur = round(max(0.1, est_pairs / cal_pps), 2)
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
