"""Review-pool rescoring, flip-rate computation, and ReviewRound completion persistence."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from fused_engine import sqlutil as su
from fused_engine.predict import write_pool_link_type
from fused_engine.splink_layer._compat import linker_link_type
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import ReviewRound, canonical_model_version_id

from .model_registry import _is_cancelled_error, _tr_pkg, _version_dir_candidates

if TYPE_CHECKING:
    from pathlib import Path

    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)


def _prev_pool_link_type(prev: Path, in_mv_lt: Any) -> tuple[str | None, bool]:
    sidecar = prev.with_suffix(".link_type")
    if sidecar.is_file():
        with contextlib.suppress(OSError):
            if lt_raw := sidecar.read_text(encoding="utf-8").strip().partition("|")[0].strip():
                return su.normalize_link_mode(lt_raw), True
    return (su.normalize_link_mode(in_mv_lt), False) if in_mv_lt else (None, False)


def _parquet_has_rows(path: Path) -> bool:
    if not (path.is_file() and su.is_valid_parquet(path)):
        return False
    with contextlib.suppress(Exception):
        return int(pq.read_metadata(path).num_rows) > 0
    return False


def _write_rescored_pool(
    con: Any, linker: Any, prev: Path, nxt: Path, round_id: str, lt: str | None, has_sidecar: bool, seed: int
) -> bool:
    try:
        _tr_pkg().score_pool_pairs(linker, prev, nxt, threshold_match_weight=None, overwrite=True)
        out_ok = nxt.is_file() and su.is_valid_parquet(nxt)
    except Exception as err:
        if _is_cancelled_error(err, con):
            raise
        logger.warning("Failed rescoring review pool %s -> %s for round %s: %s", prev, nxt, round_id, err)
        return False
    if out_ok and has_sidecar and lt is not None:
        write_pool_link_type(nxt, lt, seed=seed)
    return out_ok


def _rescore_round_pool(
    con: Any,
    linker: Any,
    prev: Path,
    nxt: Path,
    round_id: str,
    lt: str | None,
    has_sidecar: bool,
    thr_w: float,
    *,
    prev_thr: float | None = None,
    seed: int = 42,
) -> tuple[int | None, float | None]:
    pkg = _tr_pkg()
    if not pkg._write_rescored_pool(con, linker, prev, nxt, round_id, lt, has_sidecar, seed):
        return None, None
    if not (_parquet_has_rows(prev) and _parquet_has_rows(nxt)):
        return None, None
    try:
        flips, rate = pkg.compute_pool_flip_rate(con, prev, nxt, threshold_weight=thr_w, prev_threshold_weight=prev_thr)
        return flips, rate
    except Exception as err:
        if _is_cancelled_error(err, con):
            raise
        logger.warning("Failed computing pool flip rate for round %s: %s", round_id, err)
        return None, None


def _load_round_in_meta(store: ProjectStore, round_id: str) -> tuple[str | None, str, Any, float | None] | None:
    with store.get_sqlite_session() as session:
        if (r_obj := session.get(ReviewRound, round_id)) is None:
            return None
        in_ver = r_obj.model_in_version
        in_mv = _tr_pkg()._get_model_version(session, in_ver)
        in_bhash = (
            in_mv.blocking_hash if in_mv and in_mv.blocking_hash not in ("", "0000000000000000", "initial") else ""
        )
        in_mv_lt = (in_mv.settings_json or {}).get("link_type") if in_mv else None
        in_thr = float(in_mv.threshold_weight) if in_mv and in_mv.threshold_weight is not None else None
        return in_ver, in_bhash, in_mv_lt, in_thr


def _find_round_prev_pool(pool_dir: Path, in_ver: str) -> Path | None:
    cands = [
        pool_dir / name
        for v in _version_dir_candidates(in_ver)
        for name in (f"review_pool_{v}.parquet", f"{v}.parquet")
    ]
    return next((p for p in cands if p.is_file() and su.is_valid_parquet(p)), None)


def _rescore_round_if_eligible(
    con: Any,
    store: ProjectStore,
    linker: Any,
    round_id: str,
    in_meta: tuple[str | None, str, Any, float | None],
    version: str,
    thr_w: float,
    prev_thr: float | None,
    seed: int | None,
) -> tuple[int | None, float | None]:
    in_ver, in_bhash, in_mv_lt, in_thr = in_meta
    if store.in_memory or not store.pairs_dir.exists() or linker is None or not in_ver:
        return None, None
    cfg = store.read_config() if hasattr(store, "read_config") else {}
    bhash = str(cfg.get("active_blocking_hash") or in_bhash or "")
    if not bhash or (prev := _find_round_prev_pool(store.pairs_dir / bhash / "pool", in_ver)) is None:
        return None, None
    raw_lt = linker_link_type(linker)
    lt = su.normalize_link_mode(raw_lt) if raw_lt else None
    prev_lt, has_sidecar = _prev_pool_link_type(prev, in_mv_lt)
    if prev_lt is not None and lt is not None and prev_lt != lt:
        return None, None
    c_out = canonical_model_version_id(version)
    nxt = prev.parent / f"{'review_pool_' if prev.name.startswith('review_pool_') else ''}{c_out}.parquet"
    eff_prev_thr = prev_thr if prev_thr is not None else in_thr
    eff_seed = su.resolve_project_seed(cfg, seed)
    return _rescore_round_pool(
        con, linker, prev, nxt, round_id, lt, has_sidecar, thr_w, prev_thr=eff_prev_thr, seed=eff_seed
    )


def _persist_completed_round(
    store: ProjectStore,
    round_id: str,
    version: str,
    flips: int | None,
    flip_rate: float | None,
    *,
    pos_cnt: int | None = None,
    neg_cnt: int | None = None,
) -> None:
    @retriable_uow()
    def _write_round() -> None:
        cm = store.uow if hasattr(store, "uow") else store.get_sqlite_session
        with cm() as s:
            if (obj := s.get(ReviewRound, round_id)) is None:
                return
            obj.model_out_version = version
            obj.status = "completed"
            obj.finished_at = datetime.now(UTC)
            obj.pool_pair_flips = flips
            obj.pool_flip_rate = flip_rate
            if pos_cnt is not None or neg_cnt is not None:
                cur_md = dict(obj.metrics_delta_json) if isinstance(obj.metrics_delta_json, Mapping) else {}
                if pos_cnt is not None:
                    cur_md["positive_labels"] = int(pos_cnt)
                if neg_cnt is not None:
                    cur_md["negative_labels"] = int(neg_cnt)
                obj.metrics_delta_json = cur_md
            s.add(obj)

    _write_round()


def _update_round_on_retrain(
    con: Any,
    store: ProjectStore,
    linker: Any,
    round_id: str,
    version: str,
    thr_w: float,
    *,
    prev_thr: float | None = None,
    seed: int | None = None,
    pos_cnt: int | None = None,
    neg_cnt: int | None = None,
) -> None:
    if (in_meta := _load_round_in_meta(store, round_id)) is None:
        return
    flips, flip_rate = _rescore_round_if_eligible(con, store, linker, round_id, in_meta, version, thr_w, prev_thr, seed)
    _persist_completed_round(store, round_id, version, flips, flip_rate, pos_cnt=pos_cnt, neg_cnt=neg_cnt)
