"""Model version registry, atomic activation/rollback, linker cleanup, and parameter diffing."""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import sys
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard, cast

import pyarrow.parquet as pq
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.predict import compute_blocking_hash
from fused_engine.splink_layer._compat import drop_sdfs, linker_settings_dict, splink_version
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import Meta, ModelVersion, resolve_model_version, version_variants

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from fused_engine.schemas import JobContext
    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)
DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT = 2.4


def _tr_pkg() -> Any:
    return sys.modules["fused_engine.training"]


class ModelVersionNotFoundError(ValueError):
    pass


class ModelVersionRollbackError(ValueError):
    pass


def is_finite_num(val: Any) -> TypeGuard[int | float]:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def sanitize_float(val: Any) -> float:
    try:
        return 0.0 if math.isnan(f := float(val)) or math.isinf(f) else f
    except (TypeError, ValueError):
        return 0.0


def write_json_atomic(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp_{uuid.uuid4().hex[:8]}"
    try:
        tmp.write_text(json.dumps(payload, indent=indent, ensure_ascii=False), encoding="utf-8")
        su.replace_atomic(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def _version_dir_candidates(version: str) -> list[str]:
    return version_variants(version, include_bare=False)


def _update_store_active_model(store: ProjectStore, version: str, tbh: str, *, has_target_pdir: bool) -> dict[str, Any]:
    def _mutate(c: dict[str, Any]) -> dict[str, Any]:
        c["active_model_version"] = version
        if has_target_pdir:
            c["active_blocking_hash"] = tbh
        return dict(c)

    try:
        if callable(upd := getattr(store, "update_config", None)):
            return cast("dict[str, Any]", upd(_mutate))
        if hasattr(store, "read_config") and hasattr(store, "write_config"):
            cfg = _mutate(dict(store.read_config()))
            store.write_config(cfg)
            return cfg
    except Exception:
        logger.exception("Failed updating active_model_version='%s' in project config", version)
        raise
    return {}


def _target_blocking_dir_info(store: ProjectStore, target: ModelVersion) -> tuple[Path | None, str, bool]:
    pdir = (
        Path(raw_pdir)
        if not getattr(store, "in_memory", True)
        and (raw_pdir := getattr(store, "pairs_dir", None))
        and Path(raw_pdir).is_dir()
        else None
    )
    tbh = str(target.blocking_hash or "").strip()
    has_target_pdir = bool(
        pdir is not None
        and tbh
        and tbh not in ("initial", "0000000000000000")
        and "/" not in tbh
        and "\\" not in tbh
        and (pdir / tbh).is_dir()
    )
    return pdir, tbh, has_target_pdir


def _stage_active_model_config(session: Session, store: ProjectStore, target: ModelVersion) -> dict[str, Any]:
    _pdir, tbh, has_target_pdir = _target_blocking_dir_info(store, target)
    meta = session.get(Meta, 1, populate_existing=True)
    cfg = dict(meta.draft_config_json) if meta is not None and isinstance(meta.draft_config_json, dict) else {}
    cfg["active_model_version"] = target.version
    if has_target_pdir:
        cfg["active_blocking_hash"] = tbh
    now = datetime.now(UTC)
    if meta is not None:
        meta.draft_config_json = cfg
        meta.updated_at = now
        flag_modified(meta, "draft_config_json")
        session.add(meta)
    else:
        session.add(Meta(id=1, draft_config_json=cfg, updated_at=now))
    return cfg


def _refresh_store_config_cache(store: ProjectStore, cfg: dict[str, Any]) -> None:
    if hasattr(store, "_config_cache"):
        store._config_cache = copy.deepcopy(cfg)


def _sync_activated_store(
    store: ProjectStore, target: ModelVersion, *, synced_cfg: dict[str, Any] | None = None
) -> None:
    pdir, tbh, has_target_pdir = _target_blocking_dir_info(store, target)
    cfg = (
        synced_cfg
        if synced_cfg is not None
        else _update_store_active_model(store, target.version, tbh, has_target_pdir=has_target_pdir)
    )
    if callable(hv := getattr(store, "hydrate_views", None)):
        with contextlib.suppress(Exception):
            hv()
    if pdir is not None:
        vers = _version_dir_candidates(target.version)
        bh = tbh if has_target_pdir else str(cfg.get("active_blocking_hash") or "")
        sdirs = (
            [pdir / bh / "scored" / v for v in vers] if bh else [d for v in vers for d in pdir.glob(f"*/scored/{v}")]
        )
        sfiles = next(
            (
                vf
                for d in dict.fromkeys(sdirs)
                if d.is_dir() and (vf := [f for f in sorted(d.glob("*.parquet")) if su.is_valid_parquet(f)])
            ),
            [],
        )
        if sfiles:
            store.set_table_count("scored_pairs", sum(pq.read_metadata(f).num_rows for f in sfiles))


@contextlib.contextmanager
def _store_tx_locks(store: Any) -> Any:
    """Acquire store locks in strict F-062 order: _sqlite_lock -> _lock."""
    sqlite_lock = getattr(store, "_sqlite_lock", None) or contextlib.nullcontext()
    cfg_lock = getattr(store, "_lock", None) or contextlib.nullcontext()
    with sqlite_lock, cfg_lock:
        yield


def _activate_target(session: Session, store: ProjectStore, target: ModelVersion) -> ModelVersion:
    @retriable_uow()
    def _commit_applied(s: Session) -> dict[str, Any]:
        try:
            for m in s.scalars(select(ModelVersion)):
                m.applied = m.version == target.version
            target.applied = True
            cfg = _stage_active_model_config(s, store, target)
            s.commit()
            return cfg
        except Exception:
            s.rollback()
            raise

    with _store_tx_locks(store):
        synced_cfg = _commit_applied(session)
        _refresh_store_config_cache(store, synced_cfg)
    _sync_activated_store(store, target, synced_cfg=synced_cfg)
    return target


def _resolve_initial_threshold(meta: Mapping[str, Any], label_count: int) -> float:
    raw_tw = meta.get("threshold_weight")
    if raw_tw is not None:
        return float(raw_tw)
    return DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT if label_count == 0 else 0.0


def _ver_num(ver: str) -> int:
    digits = "".join(c for c in ver if c.isascii() and c.isdigit())
    return int(digits) if digits else 0


def _get_model_version(session: Session, ver: str | None) -> ModelVersion | None:
    return resolve_model_version(session, ver)


def _insert_model_version(session: Session, stamped: dict[str, Any], meta: dict[str, Any]) -> ModelVersion:
    existing = session.scalars(select(ModelVersion.version)).all()
    nums = [n for v in existing if (n := _ver_num(v)) > 0]
    new_id, applied = f"v{(max(nums) if nums else 0) + 1}", bool(meta.get("applied", not existing))
    if applied:
        for m in session.scalars(select(ModelVersion)):
            m.applied = False
    label_count = int(meta.get("label_count") or 0)
    row = ModelVersion(
        version=new_id,
        parent_version=meta.get("parent_version"),
        kind=meta.get("kind", "em"),
        settings_json=stamped,
        blocking_hash=meta.get("blocking_hash", "initial"),
        seed=int(meta["seed"]) if meta.get("seed") is not None else 42,
        label_set_id=meta.get("label_set_id"),
        label_count=label_count,
        threshold_weight=_resolve_initial_threshold(meta, label_count),
        metrics_json=meta.get("metrics", meta.get("metrics_json", {})),
        applied=applied,
        description=meta.get("description"),
        project_id=meta.get("project_id"),
        created_at=datetime.now(UTC),
    )
    session.add(row)
    return row


def _write_model_artifacts(
    project_store: ProjectStore,
    row: ModelVersion,
    stamped: dict[str, Any],
    s_ver: str,
    *,
    session_charts: dict[str, Any] | None = None,
) -> None:
    pdir = getattr(project_store, "project_dir", None)
    if pdir is None or getattr(project_store, "in_memory", False) or not Path(pdir).exists():
        return
    manifest = {
        "id": row.version,
        "version": row.version,
        "kind": row.kind,
        "parent_version": row.parent_version,
        "description": row.description,
        "project_id": row.project_id,
        "created_at": row.created_at.isoformat(),
        "label_count": row.label_count,
        "applied": row.applied,
        "blocking_hash": row.blocking_hash,
        "__fuse_splink_version": s_ver,
    }
    with contextlib.suppress(Exception):
        mdir = Path(pdir) / "models" / row.version
        for fn, data in (("settings.json", stamped), ("manifest.json", manifest), ("metrics.json", row.metrics_json)):
            write_json_atomic(mdir / fn, data)
        if session_charts:
            write_json_atomic(mdir / "session_charts.json", session_charts)


def _commit_model_version_tx(
    session: Session | None, project_store: ProjectStore, stamped: dict[str, Any], meta: dict[str, Any]
) -> tuple[ModelVersion, dict[str, Any] | None]:
    if session is not None:

        @retriable_uow()
        def _tx_sess(s: Session) -> tuple[ModelVersion, dict[str, Any] | None]:
            try:
                r = _insert_model_version(s, stamped, meta)
                cfg = _stage_active_model_config(s, project_store, r) if r.applied else None
                s.commit()
                return r, cfg
            except Exception:
                s.rollback()
                raise

        return _tx_sess(session)

    @retriable_uow()
    def _tx_uow() -> tuple[ModelVersion, dict[str, Any] | None]:
        cm = project_store.uow if hasattr(project_store, "uow") else project_store.get_sqlite_session
        with cm() as s:
            r = _insert_model_version(s, stamped, meta)
            cfg = _stage_active_model_config(s, project_store, r) if r.applied else None
            return r, cfg

    return _tx_uow()


def save_model_version(
    session: Session | None,
    project_store: ProjectStore,
    settings_dict: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    *,
    session_charts: dict[str, Any] | None = None,
) -> ModelVersion:
    meta, s_ver = metadata or {}, splink_version()
    stamped = {**settings_dict, "__fuse_splink_version": s_ver}
    raw_tw = meta.get("threshold_weight")
    if (
        raw_tw is not None
        and int(meta.get("label_count") or 0) == 0
        and abs(float(raw_tw) - DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT) <= 1e-9
    ):
        stamped["__fuse_threshold_calibrated"] = True
    with _store_tx_locks(project_store):
        row, synced_cfg = _commit_model_version_tx(session, project_store, stamped, meta)
        if synced_cfg is not None:
            _refresh_store_config_cache(project_store, synced_cfg)
    if row.applied:
        _sync_activated_store(project_store, row, synced_cfg=synced_cfg)
    _write_model_artifacts(project_store, row, stamped, s_ver, session_charts=session_charts)
    return row


def rollback_model_version(
    session: Session, project_store: ProjectStore, target_version: str | None = None
) -> ModelVersion:
    if target_version is not None:
        if (target := resolve_model_version(session, target_version)) is None:
            raise ModelVersionNotFoundError(f"Model version '{target_version}' not found.")
    else:
        active = session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
        if active is None or active.parent_version is None:
            raise ModelVersionRollbackError("Cannot rollback root model version with no parent.")
        if (target := resolve_model_version(session, active.parent_version)) is None:
            raise ModelVersionNotFoundError(f"Parent model version '{active.parent_version}' not found.")
    return _activate_target(session, project_store, target)


def _as_dict(linker: Any) -> dict[str, Any]:
    return linker_settings_dict(linker)


def _clamp_level_probs(lvl: dict[str, Any]) -> None:
    for k in ("m_probability", "u_probability"):
        if (val := lvl.get(k)) is None:
            continue
        if is_finite_num(val):
            lvl[k] = max(1e-6, min(1.0 - 1e-6, float(val)))
        else:
            lvl.pop(k, None)


def _clamp_settings_probabilities(settings: dict[str, Any]) -> dict[str, Any]:
    if "probability_two_random_records_match" in settings:
        pr = settings.get("probability_two_random_records_match")
        if is_finite_num(pr):
            settings["probability_two_random_records_match"] = max(1e-9, min(1.0 - 1e-9, float(pr)))
        elif pr is not None:
            settings.pop("probability_two_random_records_match", None)
    if isinstance(comps := settings.get("comparisons"), list):
        for comp in (c for c in comps if isinstance(c, dict)):
            for lvl in (
                lv for lv in comp.get("comparison_levels", []) if isinstance(lv, dict) and not lv.get("is_null_level")
            ):
                _clamp_level_probs(lvl)
    return settings


def _done(ctx: JobContext, step: str, rows: int = 0, ckpt: tuple[Path, dict[str, Any]] | None = None) -> None:
    out_path = ""
    if ckpt is not None:
        write_json_atomic(ckpt[0], ckpt[1], indent=None)
        out_path = str(ckpt[0])
    ctx.record_checkpoint(step=step, chunk_key="0", output_path=out_path, row_count=rows, duration_ms=0, status="done")


def _begin(
    ctx: JobContext, step: str, pct: int, saved: Mapping[str, Any] | None = None, required_key: str | None = None
) -> bool:
    if ctx.is_checkpoint_done(step, "0") and (required_key is None or (saved is not None and required_key in saved)):
        return False
    ctx.check_cancelled()
    ctx.report_progress(pct, 100)
    return True


def _resolve_temp_dir(store: Any) -> Path:
    if not getattr(store, "in_memory", False):
        return Path(store.temp_dir)
    if (base := getattr(store, "_in_memory_base_dir", None)) is None:
        base = Path(tempfile.mkdtemp(prefix="fused_pairs_"))
        store._in_memory_base_dir = base
    return Path(base) / "temp"


def _resolve_ckpt_dir(store: Any) -> Path:
    if not getattr(store, "in_memory", False):
        base = getattr(store, "cache_dir", None)
        return (Path(base) if base is not None else Path(store.project_dir) / "cache") / "checkpoints"
    return _resolve_temp_dir(store) / "checkpoints"


def cleanup_linker_tables(con: Any, linker: Any) -> None:
    if linker is None:
        return
    raw_con = getattr(con, "_raw", con)
    if isinstance(itd := getattr(linker, "_input_tables_dict", None), dict):
        with contextlib.suppress(Exception):
            drop_sdfs(*itd.values(), force=True, evict_linker=linker)
    with contextlib.suppress(Exception):
        _tr_pkg().drop_created_tables(raw_con, linker)


def _cleanup_linker_cursor(
    con: Any, linker: Any = None, extra_rel: str | None = None, temp_views: Sequence[str] = ()
) -> None:
    if con is None:
        return
    raw_con = getattr(con, "_raw", con)
    if extra_rel is not None:
        with contextlib.suppress(Exception):
            su.drop_rel(raw_con, extra_rel)
    cleanup_linker_tables(raw_con, linker)
    _tr_pkg().drop_temp_views(raw_con, temp_views)
    with contextlib.suppress(Exception):
        con.close()


def _finish_job(ctx: JobContext, store: ProjectStore, *, backup: bool = False, applied: bool = True) -> None:
    with contextlib.suppress(Exception):
        store.mark_stage_done("training", invalidate_downstream=bool(applied))
    if backup:
        with contextlib.suppress(Exception):
            store.backup_sqlite()
    ctx.report_progress(100, 100)


def _model_blocking_hash(
    con: Any,
    input_tables: Mapping[str, str],
    rules: Sequence[Any],
    *,
    link_type: str | None = None,
    metablocking: Mapping[str, Any] | None = None,
) -> str:
    if any(bc.is_rule_enabled(r) and bc.extract_rule_sql(r) for r in rules):
        return compute_blocking_hash(con, input_tables, rules, link_type=link_type, metablocking=metablocking)
    return "initial"


def _is_cancelled_error(err: BaseException, ctx: Any = None) -> bool:
    if type(err).__name__ in ("JobCancelledException", "InterruptException"):
        return True
    chk = getattr(ctx, "is_cancelled", None) or getattr(getattr(ctx, "_ctx", None), "is_cancelled", None)
    return bool(callable(chk) and chk())


def _raw_finite_prob(val: Any) -> float | None:
    return float(val) if is_finite_num(val) else None


def _finite_prob(val: Any, digits: int = 9) -> float | None:
    f = _raw_finite_prob(val)
    return round(f, digits) if f is not None else None


def _raw_bayes_weight(m_prob: float | None, u_prob: float | None) -> float | None:
    if m_prob is None or u_prob is None or m_prob <= 0.0 or u_prob <= 0.0:
        return None
    return math.log2(m_prob / u_prob)


def _bayes_weight(m_prob: float | None, u_prob: float | None) -> float | None:
    w = _raw_bayes_weight(m_prob, u_prob)
    return round(w, 4) if w is not None else None


def _level_key_and_label(lvl: Mapping[str, Any], idx: int) -> tuple[str, str]:
    sql_cond = " ".join(str(lvl.get("sql_condition") or "").split())
    label = str(lvl.get("label_for_charts") or sql_cond or f"Level {idx + 1}").strip()
    return (sql_cond or label or f"level_{idx}"), label


def _diff_level_pair(l_lvl: Mapping[str, Any], r_lvl: Mapping[str, Any], fallback_label: str) -> dict[str, Any] | None:
    m_l_raw, m_r_raw = _raw_finite_prob(l_lvl.get("m_probability")), _raw_finite_prob(r_lvl.get("m_probability"))
    u_l_raw, u_r_raw = _raw_finite_prob(l_lvl.get("u_probability")), _raw_finite_prob(r_lvl.get("u_probability"))
    if (
        (l_lvl.get("is_null_level") or r_lvl.get("is_null_level"))
        and m_l_raw is None
        and m_r_raw is None
        and u_l_raw is None
        and u_r_raw is None
    ):
        return None
    w_l_raw, w_r_raw = _raw_bayes_weight(m_l_raw, u_l_raw), _raw_bayes_weight(m_r_raw, u_r_raw)
    return {
        "label": str(r_lvl.get("label_for_charts") or l_lvl.get("label_for_charts") or fallback_label),
        "sql_condition": str(r_lvl.get("sql_condition") or l_lvl.get("sql_condition") or ""),
        "m_left": round(m_l_raw, 9) if m_l_raw is not None else None,
        "m_right": round(m_r_raw, 9) if m_r_raw is not None else None,
        "m_delta": round(m_r_raw - m_l_raw, 9) if m_l_raw is not None and m_r_raw is not None else None,
        "u_left": round(u_l_raw, 9) if u_l_raw is not None else None,
        "u_right": round(u_r_raw, 9) if u_r_raw is not None else None,
        "u_delta": round(u_r_raw - u_l_raw, 9) if u_l_raw is not None and u_r_raw is not None else None,
        "weight_left": round(w_l_raw, 4) if w_l_raw is not None else None,
        "weight_right": round(w_r_raw, 4) if w_r_raw is not None else None,
        "weight_delta": round(w_r_raw - w_l_raw, 4) if w_l_raw is not None and w_r_raw is not None else None,
        "changed": bool(l_lvl) != bool(r_lvl) or m_l_raw != m_r_raw or u_l_raw != u_r_raw,
    }


def _index_comparisons(settings: Mapping[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    raw_comps = (settings or {}).get("comparisons")
    if not isinstance(raw_comps, list):
        return out
    for idx, comp in enumerate(raw_comps):
        if not isinstance(comp, Mapping):
            continue
        col = str(
            comp.get("output_column_name")
            or comp.get("column_name")
            or comp.get("col_name")
            or comp.get("column")
            or f"comparison_{idx}"
        ).strip()
        lvls = comp.get("comparison_levels")
        out[col] = [dict(lv) for lv in lvls if isinstance(lv, Mapping)] if isinstance(lvls, list) else []
    return out


def _diff_comparison_levels(l_lvls: list[dict[str, Any]], r_lvls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    l_map = {_level_key_and_label(lv, i)[0]: (lv, _level_key_and_label(lv, i)[1]) for i, lv in enumerate(l_lvls)}
    r_map = {_level_key_and_label(lv, i)[0]: (lv, _level_key_and_label(lv, i)[1]) for i, lv in enumerate(r_lvls)}
    diffs: list[dict[str, Any]] = []
    for k in dict.fromkeys([*l_map, *r_map]):
        l_lv, l_lbl = l_map.get(k, ({}, ""))
        r_lv, r_lbl = r_map.get(k, ({}, ""))
        if (entry := _diff_level_pair(l_lv, r_lv, r_lbl or l_lbl)) is not None:
            diffs.append(entry)
    return diffs


def _effective_prior_raw(settings: Mapping[str, Any] | None) -> float | None:
    if not settings:
        return None
    raw = settings.get("probability_two_random_records_match")
    if raw is None:
        return 0.0001
    return _raw_finite_prob(raw)


def compute_model_parameter_diffs(
    left_settings: Mapping[str, Any] | None, right_settings: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Compare prior and per-comparison m/u probabilities between two model settings payloads."""
    out: dict[str, Any] = {}
    l_p_raw = _effective_prior_raw(left_settings)
    r_p_raw = _effective_prior_raw(right_settings)
    if l_p_raw is not None or r_p_raw is not None:
        out["probability_two_random_records_match"] = {
            "left": round(l_p_raw, 9) if l_p_raw is not None else None,
            "right": round(r_p_raw, 9) if r_p_raw is not None else None,
            "delta": round(r_p_raw - l_p_raw, 9) if l_p_raw is not None and r_p_raw is not None else None,
        }
    l_comps, r_comps = _index_comparisons(left_settings), _index_comparisons(right_settings)
    comp_diffs = [
        {"column": col, "levels": lv_diffs}
        for col in dict.fromkeys([*l_comps, *r_comps])
        if (lv_diffs := _diff_comparison_levels(l_comps.get(col, []), r_comps.get(col, [])))
    ]
    if comp_diffs:
        out["comparisons"] = comp_diffs
    return out
