"""Prediction job orchestration, model/settings resolution, and active cache synchronization."""

from __future__ import annotations

import contextlib
import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.predict.calibration import annotate_parquet_with_beta_calibration, extract_beta_calibration_params
from fused_engine.predict.chunked import score_pairs_chunked
from fused_engine.predict.metablock import _block_and_metablock
from fused_engine.predict.pool import _finalize_review_pool, _find_prior_pool, _write_pool_link_type
from fused_engine.predict.preflight import (
    _PROGRESS_TOTAL,
    BLOCKING_PARTITION_SIZE,
    MAX_AUTO_BLOCK_SLICES,
    _invalidate_stale_scored_floor,
    _pkg_attr,
    _resolve_metablocking_cfg,
    _valid_parquet_files,
    compute_blocking_hash,
    estimate_predict_resources,
    get_blocking_cache_dir,
    get_scored_cache_dir,
    read_scored_floor,
    write_scored_floor,
)
from fused_engine.splink_layer import predict as _sp
from fused_engine.splink_layer import tf as _tf
from fused_engine.splink_layer._compat import drop_created_tables, drop_sdfs
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import drop_temp_views, prepare_widened_multisource_views
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import ModelVersion, canonical_model_version_id
from fused_engine.storage.store import _active_ver, _ver_key

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import duckdb

    from fused_engine.schemas import JobContext
    from fused_engine.splink_layer.predict import Linker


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
    drop_sdfs_fn = _pkg_attr("drop_sdfs", drop_sdfs)
    if linker is not None:
        if isinstance(itd := getattr(linker, "_input_tables_dict", None), dict):
            with contextlib.suppress(Exception):
                drop_sdfs_fn(*itd.values(), force=True, evict_linker=linker)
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
        ctx.store.update_table_count("scored_pairs", sum(pq.read_metadata(f).num_rows for f in chosen))
    else:
        ctx.store.clear_table_counts("scored_pairs")


def _create_predict_linker(
    con: duckdb.DuckDBPyConnection, aligned_tables: Mapping[str, str], sdict: dict[str, Any], temp_dir: Path, store: Any
) -> Linker:
    create_linker = _pkg_attr("create_splink_linker", create_splink_linker)
    linker: Linker = create_linker(
        con=con, input_tables=aligned_tables, settings=sdict, temp_dir=temp_dir, validate_settings=False
    )
    with contextlib.suppress(Exception):
        cache_dir = None if getattr(store, "in_memory", False) else getattr(store, "cache_dir", None)
        _tf.materialize_tf_tables(con, linker, list(aligned_tables.values()), cache_dir=cache_dir, force=False)
    return linker


def _resolve_predict_base_dir(store: Any) -> tuple[Path, Path]:
    if not store.in_memory:
        return store.project_dir, store.temp_dir
    if (base_dir := getattr(store, "_in_memory_base_dir", None)) is None:
        base_dir = Path(tempfile.mkdtemp(prefix="fused_pairs_"))
        store._in_memory_base_dir = base_dir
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
    est_fn = _pkg_attr("estimate_predict_resources", estimate_predict_resources)
    psize_default = int(_pkg_attr("BLOCKING_PARTITION_SIZE", BLOCKING_PARTITION_SIZE))
    max_slices = int(_pkg_attr("MAX_AUTO_BLOCK_SLICES", MAX_AUTO_BLOCK_SLICES))
    if (rf := params.get("sample_fraction")) is not None:
        sfrac = float(rf)
    else:
        tot_r = sum(su.count_table_rows(con, t, ctx.store) for t in tbl_map.values())
        sfrac = 1.0 if tot_r <= 100_000 else (0.20 if tot_r <= 1_000_000 else 0.05)
    est = est_fn(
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
    pairs_per_slice = max(psize_default, min(10_000_000, mem // 128))
    return int(max(1, min(max_slices, math.ceil(max(1, est.estimated_pairs) / pairs_per_slice))))


def _prune_stale_pair_files(bdir: Path, bfiles: list[Path], sdir: Path, sfiles: list[Path]) -> None:
    for d, active in ((bdir, bfiles), (sdir, sfiles)):
        if not d.is_dir():
            continue
        keep = {p.resolve() for p in active}
        for stale in (f for f in d.glob("*.parquet") if f.is_file() and f.resolve() not in keep):
            with contextlib.suppress(OSError):
                stale.unlink(missing_ok=True)


def _latest_scored_floor(base_dir: Path, bhash: str) -> float | None:
    scored_base = base_dir / "pairs" / bhash / "scored"
    if not scored_base.is_dir():
        return None
    for vd in sorted((p for p in scored_base.iterdir() if p.is_dir()), key=_ver_key, reverse=True):
        if (stored := read_scored_floor(vd)) is not None:
            return stored
    return None


def _resolve_reusable_prior_pool(
    base_dir: Path,
    bhash: str,
    mver: str,
    pfile: Path,
    mv: ModelVersion | None,
    *,
    mode: str,
    floor: float,
    link_type: str,
    seed: int,
) -> Path | None:
    if mode != "pool":
        return None
    if (prev_pool := _find_prior_pool(pfile.parent, mv, pfile, link_type=link_type, seed=seed)) is None:
        return None
    if (cur_floor := read_scored_floor(get_scored_cache_dir(base_dir, bhash, mver))) is not None and cur_floor > (
        floor + 1e-12
    ):
        return None
    prev_ver = prev_pool.stem.removeprefix("review_pool_")
    prev_floors = [
        stored
        for ver in dict.fromkeys((prev_ver, canonical_model_version_id(prev_ver)))
        if (stored := read_scored_floor(get_scored_cache_dir(base_dir, bhash, ver))) is not None
    ]
    eff_prev_floor = prev_floors[0] if prev_floors else _latest_scored_floor(base_dir, bhash)
    if eff_prev_floor is not None and eff_prev_floor > (floor + 1e-12):
        return None
    return prev_pool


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
    beta_params: tuple[float, float, float] | None = None,
) -> None:
    sync_active = _pkg_attr("_sync_active_blocking_hash", _sync_active_blocking_hash)
    ctx.check_cancelled()
    ctx.report_progress(500, _PROGRESS_TOTAL, eta_s=2)
    _sp.score_pool_pairs(linker, prev_pool, pfile, threshold_match_weight=None, overwrite=True)
    if beta_params is not None:
        annotate_parquet_with_beta_calibration(con, pfile, beta_params)
    _write_pool_link_type(pfile, eff_link_type, seed=seed)
    ctx.record_checkpoint("pool", "0_0", str(pfile), pq.read_metadata(pfile).num_rows, 0)
    _sync_model_blocking_hash(ctx, mv, bhash)
    if str(cfg.get("active_blocking_hash") or "").strip() != bhash:
        _restore_scored_pairs_count(ctx, base_dir, bhash, sync_active(ctx, bhash))
    ctx.report_progress(_PROGRESS_TOTAL, _PROGRESS_TOTAL, eta_s=0)


def _score_and_persist_chunks(
    con: duckdb.DuckDBPyConnection,
    bdir: Path,
    sdir: Path,
    bfiles: list[Path],
    *,
    linker: Linker,
    floor: float,
    ctx: JobContext,
    beta_params: tuple[float, float, float] | None = None,
) -> list[Path]:
    score_fn = _pkg_attr("score_pairs_chunked", score_pairs_chunked)
    _invalidate_stale_scored_floor(sdir, floor)
    sfiles: list[Path] = score_fn(
        con, bdir, sdir, linker=linker, threshold_match_weight=floor, ctx=ctx, blocked_files=bfiles
    )
    if beta_params is not None:
        for sf in sfiles:
            annotate_parquet_with_beta_calibration(con, sf, beta_params)
    _prune_stale_pair_files(bdir, bfiles, sdir, sfiles)
    write_scored_floor(sdir, floor)
    return sfiles


def _resolve_predict_beta_params(
    mv: ModelVersion | None, params: Mapping[str, Any]
) -> tuple[float, float, float] | None:
    return extract_beta_calibration_params(mv) if bool(params.get("use_beta_calibration", False)) else None


def _finalize_and_calibrate_pool(
    con: duckdb.DuckDBPyConnection,
    ctx: JobContext,
    mv: ModelVersion | None,
    base_dir: Path,
    bhash: str,
    params: dict[str, Any],
    sfiles: list[Path],
    pfile: Path,
    center: float,
    pool_size: int,
    eff_link_type: str,
    sdict: dict[str, Any],
    mode: str,
    *,
    eff_seed: int,
    beta_params: tuple[float, float, float] | None,
) -> None:
    sync_active = _pkg_attr("_sync_active_blocking_hash", _sync_active_blocking_hash)
    _sync_model_blocking_hash(ctx, mv, bhash)
    cfg = sync_active(ctx, bhash)
    if not ctx.store.in_memory:
        _restore_scored_pairs_count(ctx, base_dir, bhash, cfg)
    _finalize_review_pool(con, ctx, cfg, params, sfiles, pfile, center, pool_size, eff_link_type, sdict, mode)
    if beta_params is not None and pfile.is_file():
        annotate_parquet_with_beta_calibration(con, pfile, beta_params)
        _write_pool_link_type(pfile, eff_link_type, seed=eff_seed)


def run_predict_job(ctx: JobContext) -> None:
    ctx.check_cancelled()
    con = ctx.get_duckdb_cursor()
    linker: Linker | None = None
    temp_views: list[str] = []
    psize_default = int(_pkg_attr("BLOCKING_PARTITION_SIZE", BLOCKING_PARTITION_SIZE))
    try:
        params = ctx.params or {}
        mode, pool_size = str(params.get("mode", "pool")).lower(), int(params.get("pool_size") or 200_000)
        partition_size = max(1, int(cs)) if (cs := params.get("chunk_size")) is not None else psize_default
        mv, mver, center, floor = _resolve_predict_model(ctx, params)
        beta_params = _resolve_predict_beta_params(mv, params)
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
            prev_pool := _resolve_reusable_prior_pool(
                base_dir, bhash, mver, pfile, mv, mode=mode, floor=floor, link_type=eff_link_type, seed=eff_seed
            )
        ) is not None:
            linker = _create_predict_linker(con, aligned_tables, sdict, temp_dir, ctx.store)
            _run_pool_rescore_fast_path(
                con,
                ctx,
                mv,
                cfg,
                base_dir,
                bhash,
                prev_pool,
                pfile,
                eff_link_type,
                linker,
                seed=eff_seed,
                beta_params=beta_params,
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
        sfiles = _score_and_persist_chunks(
            con, bdir, sdir, bfiles, linker=linker, floor=floor, ctx=ctx, beta_params=beta_params
        )
        _finalize_and_calibrate_pool(
            con,
            ctx,
            mv,
            base_dir,
            bhash,
            params,
            sfiles,
            pfile,
            center,
            pool_size,
            eff_link_type,
            sdict,
            mode,
            eff_seed=eff_seed,
            beta_params=beta_params,
        )
        ctx.report_progress(_PROGRESS_TOTAL, _PROGRESS_TOTAL, eta_s=0)
    finally:
        _cleanup_predict_cursor(con, linker, temp_views=temp_views)
