"""Model training, active-learning retraining, and version persistence (P-09, G-06, S-18, P-10, P-14)."""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import re
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard, cast

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import func, select, text
from sqlglot import exp

import fused_engine.splink_layer.training as _st
from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.predict import compute_blocking_hash, run_predict_job, write_pool_link_type
from fused_engine.review import materialize_holdout_candidates, sample_holdout_bands
from fused_engine.splink_layer._compat import drop_created_tables, drop_sdfs, linker_tf_column_names, splink_version
from fused_engine.splink_layer.predict import compute_pool_flip_rate, create_splink_linker, score_pool_pairs
from fused_engine.splink_layer.slt_scoring import drop_temp_views, prepare_widened_multisource_views
from fused_engine.splink_layer.tf import materialize_tf_tables
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound, _uuid7_str, canonical_model_version_id

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy.orm import Session

    from fused_engine.schemas import JobContext
    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)
DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT = 2.4
estimate_m_from_pairwise_labels = _st.estimate_m_from_pairwise_labels
estimate_u_from_pairwise_labels = _st.estimate_u_from_pairwise_labels
estimate_parameters_using_expectation_maximisation = _st.estimate_parameters_using_expectation_maximisation
estimate_u_using_random_sampling = _st.estimate_u_using_random_sampling
_INT_TYPES = frozenset({"TINYINT", "SMALLINT", "INTEGER", "INT", "INT1", "INT2", "INT4", "INT8", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT", "INT128", "UINT128"})


class ModelVersionNotFoundError(ValueError):
    pass


class ModelVersionRollbackError(ValueError):
    pass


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


def _sync_activated_store(store: ProjectStore, target: ModelVersion) -> None:
    pdir = Path(raw_pdir) if not getattr(store, "in_memory", True) and (raw_pdir := getattr(store, "pairs_dir", None)) and Path(raw_pdir).is_dir() else None
    tbh = str(target.blocking_hash or "").strip()
    has_target_pdir = bool(pdir is not None and tbh and tbh not in ("initial", "0000000000000000") and "/" not in tbh and "\\" not in tbh and (pdir / tbh).is_dir())
    cfg: dict[str, Any] = {}
    if hasattr(store, "read_config"):
        with contextlib.suppress(Exception):
            cfg = {**store.read_config(), "active_model_version": target.version}
            if has_target_pdir:
                cfg["active_blocking_hash"] = tbh
            store.write_config(cfg)
    if callable(hv := getattr(store, "hydrate_views", None)):
        with contextlib.suppress(Exception):
            hv()
    if pdir is not None:
        cver = canonical_model_version_id(target.version)
        vers = list(dict.fromkeys([cver, target.version, *([f"v{int(d)}", f"v{int(d):04d}"] if (d := cver.removeprefix("v")).isascii() and d.isdigit() else [])]))
        bh = tbh if has_target_pdir else str(cfg.get("active_blocking_hash") or "")
        sdirs = [pdir / bh / "scored" / v for v in vers] if bh else [d for v in vers for d in pdir.glob(f"*/scored/{v}")]
        sfiles = next((vf for d in dict.fromkeys(sdirs) if d.is_dir() and (vf := [f for f in sorted(d.glob("*.parquet")) if su.is_valid_parquet(f)])), [])
        if sfiles:
            store.set_table_count("scored_pairs", sum(pq.read_metadata(f).num_rows for f in sfiles))


def _activate_target(session: Session, store: ProjectStore, target: ModelVersion) -> ModelVersion:
    @retriable_uow()
    def _commit_applied(s: Session) -> None:
        for m in s.scalars(select(ModelVersion)):
            m.applied = m.version == target.version
        target.applied = True
        s.commit()

    _commit_applied(session)
    _sync_activated_store(store, target)
    return target


def _resolve_initial_threshold(meta: Mapping[str, Any], label_count: int) -> float:
    raw_tw = meta.get("threshold_weight")
    if raw_tw is not None:
        return float(raw_tw)
    return DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT if label_count == 0 else 0.0


def _insert_model_version(session: Session, stamped: dict[str, Any], meta: dict[str, Any]) -> ModelVersion:
    existing = session.scalars(select(ModelVersion.version)).all()
    nums = [int(d) for v in existing if (d := "".join(c for c in v if c.isascii() and c.isdigit()))]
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


def _write_model_artifacts(project_store: ProjectStore, row: ModelVersion, stamped: dict[str, Any], s_ver: str, *, session_charts: dict[str, Any] | None = None) -> None:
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


def save_model_version(session: Session | None, project_store: ProjectStore, settings_dict: dict[str, Any], metadata: dict[str, Any] | None = None, *, session_charts: dict[str, Any] | None = None) -> ModelVersion:
    meta, s_ver = metadata or {}, splink_version()
    stamped = {**settings_dict, "__fuse_splink_version": s_ver}
    raw_tw = meta.get("threshold_weight")
    if raw_tw is not None and int(meta.get("label_count") or 0) == 0 and abs(float(raw_tw) - DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT) <= 1e-9:
        stamped["__fuse_threshold_calibrated"] = True
    if session is not None:

        @retriable_uow()
        def _tx_sess(s: Session) -> ModelVersion:
            r = _insert_model_version(s, stamped, meta)
            s.commit()
            return r

        row = _tx_sess(session)
    else:

        @retriable_uow()
        def _tx_uow() -> ModelVersion:
            cm = project_store.uow if hasattr(project_store, "uow") else project_store.get_sqlite_session
            with cm() as s:
                return _insert_model_version(s, stamped, meta)

        row = _tx_uow()
    if row.applied:
        _sync_activated_store(project_store, row)
    _write_model_artifacts(project_store, row, stamped, s_ver, session_charts=session_charts)
    return row


def rollback_model_version(session: Session, project_store: ProjectStore, target_version: str | None = None) -> ModelVersion:
    if target_version is not None:
        if (target := session.get(ModelVersion, target_version)) is None:
            raise ModelVersionNotFoundError(f"Model version '{target_version}' not found.")
    else:
        active = session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
        if active is None or active.parent_version is None:
            raise ModelVersionRollbackError("Cannot rollback root model version with no parent.")
        if (target := session.get(ModelVersion, active.parent_version)) is None:
            raise ModelVersionNotFoundError(f"Parent model version '{active.parent_version}' not found.")
    return _activate_target(session, project_store, target)


def _as_dict(linker: Any) -> dict[str, Any]:
    return dict(cast("Any", linker._settings_obj).as_dict())


def _is_finite_num(val: Any) -> TypeGuard[int | float]:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _clamp_level_probs(lvl: dict[str, Any]) -> None:
    for k in ("m_probability", "u_probability"):
        if (val := lvl.get(k)) is None:
            continue
        if _is_finite_num(val):
            lvl[k] = max(1e-6, min(1.0 - 1e-6, float(val)))
        else:
            lvl.pop(k, None)


def _clamp_settings_probabilities(settings: dict[str, Any]) -> dict[str, Any]:
    if "probability_two_random_records_match" in settings:
        pr = settings.get("probability_two_random_records_match")
        if _is_finite_num(pr):
            settings["probability_two_random_records_match"] = max(1e-9, min(1.0 - 1e-9, float(pr)))
        elif pr is not None:
            settings.pop("probability_two_random_records_match", None)
    if isinstance(comps := settings.get("comparisons"), list):
        for comp in (c for c in comps if isinstance(c, dict)):
            for lvl in (lv for lv in comp.get("comparison_levels", []) if isinstance(lv, dict) and not lv.get("is_null_level")):
                _clamp_level_probs(lvl)
    return settings


def _comp_cols(comp: Any) -> list[str]:
    if not isinstance(comp, dict):
        with contextlib.suppress(Exception):
            comp = comp.get_comparison("duckdb").as_dict() if callable(getattr(comp, "get_comparison", None)) else comp.as_dict()
    if not isinstance(comp, dict):
        c = getattr(comp, "column_name", None) or getattr(comp, "col_name", None) or getattr(comp, "output_column_name", None)
        return [str(c)] if c else []
    found: list[str] = []
    for lv in comp.get("comparison_levels", []):
        cd = lv.get("sql_condition") if isinstance(lv, dict) else getattr(lv, "sql_condition", None)
        if not cd or str(cd).strip().upper() == "ELSE":
            continue
        if (ast := bc._norm_ast(str(cd))) is not None and (ast_cols := [col.name for col in ast.find_all(exp.Column) if (col.table or "").lower() in ("l", "r") and col.name]):
            found.extend(ast_cols)
        elif m := re.search(r'"((?:[^"]|"")+)_l"|([a-zA-Z0-9_]+)_l\b', str(cd)):
            found.append(m.group(1).replace('""', '"') if m.group(1) else m.group(2))
    if dedup := list(dict.fromkeys(found)):
        return dedup
    c = comp.get("column_name") or comp.get("col_name") or comp.get("column") or comp.get("output_column_name")
    return [str(c)] if c else []


def _ensure_em_comparison_coverage(rules_to_train: list[str], comparisons: list[Any], candidate_blocking_rules: list[str] | None = None) -> list[str]:
    comp_col_sets = [cs for comp in comparisons if (cs := _comp_cols(comp))]
    if len(comp_col_sets) < 2 or not rules_to_train:
        return list(rules_to_train)
    out, candidates = list(rules_to_train), [r for r in (candidate_blocking_rules or []) if r]
    all_cols = list(dict.fromkeys(c for cs in comp_col_sets for c in cs))
    for cs in comp_col_sets:
        pats = [re.compile(rf'\b{re.escape(c)}\b|"{re.escape(c.replace(chr(34), chr(34) * 2))}"', re.IGNORECASE) for c in cs]
        if not all(any(p.search(r) for p in pats) for r in out):
            continue
        if (cand := next((r for r in candidates if not any(p.search(r) for p in pats)), None)) is not None:
            if cand not in out:
                out.append(cand)
        elif len(others := [c for c in all_cols if c.lower() not in {x.lower() for x in cs}]) >= 2:
            q0, q1 = others[0].replace('"', '""'), others[1].replace('"', '""')
            if (rule := f'l."{q0}" = r."{q0}" AND l."{q1}" = r."{q1}"') not in out:
                out.append(rule)
    return out


def _raise_holdout_retrain_forbidden() -> None:
    raise FuseProblemError(409, "Cannot retrain model using holdout evaluation dataset.", title="Holdout Retrain Forbidden", code="HOLDOUT_RETRAIN_FORBIDDEN", remediation="Select an active-learning ('human') label set for model training.")


def _check_training_quarantine(session: Session, lsid: str | None, round_id: str | None) -> None:
    if lsid is not None:
        ls = session.get(LabelSet, lsid)
        if ls is None:
            raise ValueError(f"Label set '{lsid}' does not exist.")
        if ls.kind == "holdout":
            _raise_holdout_retrain_forbidden()
    if round_id is not None and (rr := session.get(ReviewRound, round_id)) is not None and isinstance(rr.metrics_delta_json, dict) and rr.metrics_delta_json.get("kind") == "holdout_4band":
        _raise_holdout_retrain_forbidden()


def _validate_training_rule(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError("training_rule must be a SQL rule string.")
    return bc.validate_blocking_sql(s) if (s := raw.strip()) else None


def _validate_deterministic_rules(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        items: list[Any] = [raw]
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        items = list(raw)
    else:
        raise ValueError("deterministic_matching_rules must be a list of SQL rule strings.")
    cleaned = [bc.validate_blocking_sql(sql) for r in items if (sql := bc.extract_rule_sql(r).strip())]
    return cleaned or None


def _resolve_deterministic_rules(params: Mapping[str, Any], cfg: Mapping[str, Any]) -> list[str] | None:
    return _validate_deterministic_rules(params.get("deterministic_matching_rules")) or _validate_deterministic_rules(cfg.get("deterministic_matching_rules"))


def validate_training_params(params: dict[str, Any], store: ProjectStore) -> None:
    if (mp := params.get("max_pairs")) is not None and mp <= 0:
        raise ValueError(f"max_pairs must be greater than 0, got {mp}")
    if (sp := params.get("record_sample_proportion")) is not None and sp <= 0.0:
        raise ValueError(f"record_sample_proportion must be greater than 0, got {sp}")
    _validate_training_rule(params.get("training_rule"))
    _validate_deterministic_rules(params.get("training_rules"))
    _validate_deterministic_rules(params.get("deterministic_matching_rules"))
    lsid, kind = params.get("label_set_id"), params.get("kind")
    if kind in ("retrain_round", "train_retrain_round") and not lsid:
        raise ValueError("label_set_id is required for retrain_round job.")
    rid = str(params["round_id"]) if params.get("round_id") is not None else None
    if lsid is not None or rid is not None:
        with store.get_sqlite_session() as session:
            _check_training_quarantine(session, str(lsid) if lsid is not None else None, rid)


def _done(ctx: JobContext, step: str, rows: int = 0, ckpt: tuple[Path, dict[str, Any]] | None = None) -> None:
    if ckpt is not None:
        write_json_atomic(ckpt[0], ckpt[1], indent=None)
    ctx.record_checkpoint(step=step, chunk_key="0", output_path="", row_count=rows, duration_ms=0, status="done")


def _begin(ctx: JobContext, step: str, pct: int) -> bool:
    if ctx.is_checkpoint_done(step, "0"):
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


def _init_env(ctx: JobContext, params: dict[str, Any], prefix: str, label: str) -> tuple[Any, dict[str, Any], int, dict[str, str], Path, dict[str, Any]]:
    validate_training_params(params, ctx.store)
    ctx.check_cancelled()
    if _begin(ctx, "init", 10):
        _done(ctx, "init")
    con = ctx.get_duckdb_cursor()
    try:
        cfg = ctx.store.read_config()
        seed = su.resolve_project_seed(cfg, params.get("seed"))
        su.apply_deterministic_seed(con, seed)
        if not (input_tables := su.resolve_input_tables(con, cfg)):
            raise ValueError(f"Input tables are required for {label}.")
        ckpt_file, saved = _resolve_temp_dir(ctx.store) / f"{prefix}_{ctx.job_id}.json", dict[str, Any]()
        with contextlib.suppress(Exception):
            if ckpt_file.exists():
                saved = cast("dict[str, Any]", json.loads(ckpt_file.read_text(encoding="utf-8")))
        return con, cfg, seed, input_tables, ckpt_file, saved
    except Exception:
        with contextlib.suppress(Exception):
            con.close()
        raise


def _cleanup_linker_cursor(con: Any, linker: Any = None, extra_rel: str | None = None, temp_views: Sequence[str] = ()) -> None:
    if con is None:
        return
    raw_con = getattr(con, "_raw", con)
    if extra_rel is not None:
        with contextlib.suppress(Exception):
            su.drop_rel(raw_con, extra_rel)
    if linker is not None:
        if isinstance(itd := getattr(linker, "_input_tables_dict", None), dict):
            with contextlib.suppress(Exception):
                drop_sdfs(*itd.values(), force=True, evict_linker=linker)
        with contextlib.suppress(Exception):
            drop_created_tables(raw_con, linker)
    drop_temp_views(raw_con, temp_views)
    with contextlib.suppress(Exception):
        con.close()


def _finish_job(ctx: JobContext, store: ProjectStore, *, backup: bool = False, applied: bool = True) -> None:
    with contextlib.suppress(Exception):
        store.mark_stage_done("training", invalidate_downstream=bool(applied))
    if backup:
        with contextlib.suppress(Exception):
            store.backup_sqlite()
    ctx.report_progress(100, 100)


def _model_blocking_hash(con: Any, input_tables: Mapping[str, str], rules: Sequence[Any]) -> str:
    if any(bc.is_rule_enabled(r) and bc.extract_rule_sql(r) for r in rules):
        return compute_blocking_hash(con, input_tables, rules)
    return "initial"


def _retrain_blocking_rules(con: Any, aligned_tables: Mapping[str, str], cfg: Mapping[str, Any], settings_dict: Mapping[str, Any]) -> list[Any]:
    expanded = [b for r in (cfg.get("blocking") or []) for b in bc.expand_blocking_rule(r)]
    return bc.filter_rules_for_tables(con, list(aligned_tables.values()), expanded) or list(settings_dict.get("blocking_rules_to_generate_predictions") or [])


def _resolve_rules(con: Any, input_tables: dict[str, str], params: dict[str, Any], cfg: dict[str, Any], kind: str, comparisons: list[Any]) -> tuple[list[str], list[Any], int]:
    tr_override = _validate_training_rule(params.get("training_rule"))
    raw_tr: list[Any] = [tr_override] if tr_override else list(params.get("training_rules") or cfg.get("training_rules") or cfg.get("blocking") or [])
    tr = [s for r in raw_tr if bc.is_rule_enabled(r) and not bc.extract_rule_arrays(r) and (s := bc.extract_rule_sql(r))]
    if not tr and kind not in ("u", "prior"):
        raise ValueError("rules_to_train is required for EM training.")
    br: list[Any] = [b for r in (params.get("blocking_rules_to_generate_predictions") or cfg.get("blocking") or raw_tr) for b in bc.expand_blocking_rule(r)]
    tl = list(input_tables.values())
    br, tr = bc.filter_rules_for_tables(con, tl, br), bc.filter_rules_for_tables(con, tl, tr)
    if not tr and kind not in ("u", "prior"):
        raise ValueError("rules_to_train is required for EM training.")
    return _ensure_em_comparison_coverage(tr, comparisons, [b for b in br if isinstance(b, str)]), br, len(tr)


def _is_cancelled_error(err: BaseException, ctx: Any = None) -> bool:
    if type(err).__name__ in ("JobCancelledException", "InterruptException"):
        return True
    chk = getattr(ctx, "is_cancelled", None) or getattr(getattr(ctx, "_ctx", None), "is_cancelled", None)
    return bool(callable(chk) and chk())


def _capture_chart_spec(obj: Any, method_name: str) -> dict[str, Any] | None:
    fn = getattr(obj, method_name, None)
    if not callable(fn):
        return None
    with contextlib.suppress(Exception):
        return _st.normalize_splink_chart_spec(fn())
    return None


def _capture_em_session_entry(sess: Any, idx: int, rule: str) -> dict[str, Any] | None:
    if sess is None:
        return None
    entry: dict[str, Any] = {"session_index": idx, "blocking_rule": rule}
    for method_name in ("m_u_values_interactive_history_chart", "match_weights_interactive_history_chart", "probability_two_random_records_match_iteration_chart"):
        if (spec := _capture_chart_spec(sess, method_name)) is not None:
            entry[method_name] = spec
    return entry if len(entry) > 2 else None


def _build_session_charts_payload(linker: Any, session_entries: list[dict[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if session_entries:
        payload["sessions"] = session_entries
    if (vis := getattr(linker, "visualisations", None)) is not None and (pec := _capture_chart_spec(vis, "parameter_estimate_comparisons_chart")) is not None:
        payload["parameter_estimate_comparisons_chart"] = pec
    return payload


def _resolve_em_proportion(total_rows: int, params: Mapping[str, Any]) -> float:
    rsp = params.get("record_sample_proportion")
    em_prop = min(1.0, 500_000.0 / total_rows) if (total_rows > 500_000 and rsp is None) else float(rsp or 1.0)
    if total_rows > 0 and em_prop < 1.0 and int(total_rows * em_prop) < 10:
        em_prop = max(em_prop, min(1.0, 10.0 / total_rows))
    return em_prop


def _resolve_em_rule_max_pairs(linker: Any, rule: str, base_max: int | None, em_prop: float) -> int | None:
    if base_max is not None or not (0.0 < em_prop < 1.0):
        return base_max
    p_hat = _st.probe_em_rule_pair_count(linker, rule, em_prop)
    if p_hat is None or p_hat <= 0.0:
        return None
    return max(1, round(p_hat * (em_prop**2)))


def _run_em_sessions(ctx: JobContext, linker: Any, rules: list[str], init_cnt: int, total_rows: int, params: dict[str, Any]) -> dict[str, Any]:
    em_max: int | None = params.get("max_pairs") or (1_000_000 if total_rows > 500_000 else None)
    em_prop = _resolve_em_proportion(total_rows, params)
    fix_u = True if params.get("fix_u_probabilities") is None else bool(params["fix_u_probabilities"])
    est_no_tf = True if params.get("estimate_without_term_frequencies") is None else bool(params["estimate_without_term_frequencies"])
    ok, last_err, session_entries = 0, None, list[dict[str, Any]]()
    for idx, rule in enumerate(rules):
        ctx.check_cancelled()
        rule_max = _resolve_em_rule_max_pairs(linker, rule, em_max, em_prop)
        try:
            sess = estimate_parameters_using_expectation_maximisation(linker, training_rule=rule, fix_u_probabilities=fix_u, estimate_without_term_frequencies=est_no_tf, max_pairs=rule_max, record_sample_proportion=em_prop)
            _st.clamp_linker_probabilities(linker)
            ok += 1
            if (entry := _capture_em_session_entry(sess, idx, rule)) is not None:
                session_entries.append(entry)
        except Exception as err:
            if _is_cancelled_error(err, ctx):
                raise
            last_err = err
            if idx == 0 and init_cnt == 1:
                raise ValueError(f"EM training failed on rule '{rule}'. The dataset or sample size may be too small: {err}") from err
    if ok == 0 and last_err is not None:
        raise ValueError(f"All EM training sessions failed. Sample size or candidate pair counts too small: {last_err}") from last_err
    _st.clamp_linker_probabilities(linker)
    return _build_session_charts_payload(linker, session_entries)


def _extract_settings_tf_columns(settings_dict: Mapping[str, Any]) -> list[str]:
    cols: list[str] = []
    for comp in settings_dict.get("comparisons") or ():
        if not isinstance(comp, Mapping):
            continue
        comp_col = str(comp.get("output_column_name") or comp.get("column_name") or "").strip()
        for lv in comp.get("comparison_levels") or ():
            if isinstance(lv, Mapping) and (tf_val := lv.get("tf_adjustment_column") or lv.get("tf_adjustment")):
                cols.append(str(tf_val) if isinstance(tf_val, str) and tf_val else comp_col)
        if (comp.get("term_frequency_adjustments") or comp.get("tf_adjustment_column")) and comp_col:
            cols.append(str(comp.get("tf_adjustment_column") or comp_col))
    return [c for c in cols if c]


def _collect_tf_columns(linker: Any, settings_dict: Mapping[str, Any], params: Mapping[str, Any]) -> list[str]:
    raw_cols = [*linker_tf_column_names(linker), *_extract_settings_tf_columns(settings_dict), *(str(c) for c in (params.get("tf_adjustment_columns") or ()))]
    seen, out = set[str](), list[str]()
    for raw in raw_cols:
        col = su.unquote_identifier(str(raw)).strip()
        if col and su.SAFE_IDENTIFIER_REGEX.match(col) and col.lower() not in seen:
            seen.add(col.lower())
            out.append(col)
    return out


def _linker_input_column_map(con: Any, linker: Any) -> dict[str, str]:
    cols: dict[str, str] = {}
    for sdf in (getattr(linker, "_input_tables_dict", None) or {}).values():
        if isinstance(pn := getattr(sdf, "physical_name", None), str) and pn:
            with contextlib.suppress(Exception):
                for row in con.execute(f"DESCRIBE {su.escape_identifier(pn)}").fetchall():
                    cname = str(row[0])
                    cols.setdefault(cname.lower(), cname)
            if cols:
                break
    return cols


def _materialize_tf_tables(con: Any, store: ProjectStore, linker: Any, aligned_tables: Mapping[str, str], settings_dict: Mapping[str, Any], params: Mapping[str, Any]) -> list[str]:
    if params.get("materialize_tf_tables") is False or getattr(linker, "_db_api", None) is None:
        return []
    if not (tf_cols := _collect_tf_columns(linker, settings_dict, params)):
        return []
    col_map = _linker_input_column_map(con, linker)
    actual_cols = [col_map[c.lower()] for c in tf_cols if c.lower() in col_map]
    if not actual_cols:
        return []
    cache_dir = None if getattr(store, "in_memory", False) else store.cache_dir
    try:
        materialize_tf_tables(con, linker, aligned_tables, cache_dir=cache_dir, columns=actual_cols, force=True)
    except Exception as exc:
        if _is_cancelled_error(exc, con):
            raise
        logger.warning("Failed materializing TF tables %s: %s", actual_cols, exc)
        return []
    return actual_cols


def _apply_tf_column_overrides(comparisons: Sequence[Any], tf_override_cols: Sequence[str] | None) -> list[Any]:
    if not tf_override_cols:
        return list(comparisons)
    wanted = {su.unquote_identifier(str(c)).strip().lower() for c in tf_override_cols if str(c).strip()}
    out: list[Any] = []
    for comp in comparisons:
        if not isinstance(comp, Mapping):
            out.append(comp)
            continue
        cc = dict(comp)
        comp_col = str(cc.get("output_column_name") or cc.get("column_name") or cc.get("col_name") or cc.get("column") or "").strip()
        if comp_col.lower() in wanted:
            if isinstance(lvs := cc.get("comparison_levels"), list):
                new_lvs = [dict(lv) if isinstance(lv, Mapping) else lv for lv in lvs]
                for lv in new_lvs:
                    if isinstance(lv, dict) and not lv.get("is_null_level") and str(lv.get("sql_condition") or "").strip().upper() != "ELSE":
                        lv.setdefault("tf_adjustment", True)
                        break
                cc["comparison_levels"] = new_lvs
            else:
                cc.setdefault("term_frequency_adjustments", True)
        out.append(cc)
    return out


def _run_prior_stage(ctx: JobContext, con: Any, aligned_tables: dict[str, str], cfg: dict[str, Any], params: dict[str, Any], kind: str, link_type: str, uid_col: str, seed: int, saved: dict[str, Any], ckpt_file: Path) -> Any:
    prior_prob = saved.get("prior_prob")
    det_rules = _validate_deterministic_rules(params.get("deterministic_matching_rules")) if kind == "u" else _resolve_deterministic_rules(params, cfg)
    if _begin(ctx, "prior", 30):
        if det_rules or kind == "prior":
            prior_prob = _st.estimate_probability_two_random_records_match(
                con=con,
                table_name=str(next(iter(aligned_tables.values()))),
                deterministic_matching_rules=det_rules,
                recall=float(params.get("recall") or cfg.get("deterministic_recall") or 0.7),
                record_sample_proportion=float(params.get("record_sample_proportion") or 1.0),
                deterministic_seed=seed,
                input_tables=aligned_tables,
                link_type=link_type,
                unique_id_column_name=uid_col,
            )
            saved["prior_prob"] = prior_prob
        _done(ctx, "prior", ckpt=(ckpt_file, saved) if (det_rules or kind == "prior") else None)
    return prior_prob


def _prepare_training_linker_inputs(
    con: Any, cfg: dict[str, Any], input_tables: dict[str, str], aligned_tables: dict[str, str], temp_views: list[str], params: dict[str, Any], kind: str, link_type: str, uid_col: str, prior_prob: Any, saved: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, str], list[str], list[Any], int]:
    raw_cmps = params.get("comparisons") or cfg.get("comparisons", [])
    if not raw_cmps:
        raise ValueError("Comparisons are required for training.")
    comparisons = _apply_tf_column_overrides(raw_cmps, params.get("tf_adjustment_columns"))
    rules_to_train, blocking_rules, init_cnt = _resolve_rules(con, aligned_tables, params, cfg, kind, comparisons)
    if "settings_dict" in saved:
        settings_dict = dict(saved["settings_dict"])
    else:
        settings_dict = {"link_type": link_type, "unique_id_column_name": uid_col, "blocking_rules_to_generate_predictions": blocking_rules, "comparisons": comparisons}
        if prior_prob is not None:
            settings_dict["probability_two_random_records_match"] = max(1e-9, min(1.0 - 1e-9, float(prior_prob)))
    if not settings_dict.get("unique_id_column_name"):
        settings_dict["unique_id_column_name"] = uid_col
    if params.get("max_iterations") is not None:
        settings_dict["max_iterations"] = int(params["max_iterations"])
    tol_raw = params.get("em_convergence") if params.get("em_convergence") is not None else params.get("tolerance")
    if tol_raw is not None:
        settings_dict["em_convergence"] = float(tol_raw)
    if str(settings_dict["unique_id_column_name"]).lower() != uid_col.lower():
        aligned_tables = prepare_widened_multisource_views(con, input_tables, temp_views, cfg=cfg, uid_col=str(settings_dict["unique_id_column_name"]))
    return settings_dict, aligned_tables, rules_to_train, blocking_rules, init_cnt


def _save_trained_model(
    ctx: JobContext, con: Any, store: ProjectStore, linker: Any, input_tables: dict[str, str], blocking_rules: list[Any], settings_dict: dict[str, Any], params: dict[str, Any], kind: str, seed: int, saved: dict[str, Any], ckpt_file: Path
) -> None:
    if not _begin(ctx, "save_model", 95):
        return
    if not saved.get("model_version"):
        _st.clamp_linker_probabilities(linker)
        meta: dict[str, Any] = {
            "kind": kind,
            "seed": seed,
            "blocking_hash": _model_blocking_hash(con, input_tables, blocking_rules or settings_dict.get("blocking_rules_to_generate_predictions") or []),
            "label_set_id": params.get("label_set_id"),
            "description": f"Trained model ({kind}, seed={seed})",
            "metrics": {},
            "applied": bool(params.get("applied", True)),
        }
        if params.get("threshold_weight") is not None:
            meta["threshold_weight"] = float(params["threshold_weight"])
        mv = save_model_version(None, store, _clamp_settings_probabilities(_as_dict(linker)), meta, session_charts=saved.get("session_charts"))
        saved["model_version"] = mv.version
    _done(ctx, "save_model", ckpt=(ckpt_file, saved))


def run_training_job(ctx: JobContext) -> None:
    store, params = ctx.store, dict(getattr(ctx, "params", {}) or {})
    con: Any = None
    linker: Any = None
    temp_views: list[str] = []
    try:
        con, cfg, seed, input_tables, ckpt_file, saved = _init_env(ctx, params, "train_ckpt", "training")
        kind, link_type = params.get("kind", "em"), su.resolve_link_type(cfg, len(input_tables))
        first_src, first_tbl = next(iter(input_tables.items()))
        uid_col = str(params.get("unique_id_column_name") or cfg.get("unique_id_column_name") or su.resolve_unique_id_col(con, first_tbl, cfg=cfg, source_name=first_src))
        aligned_tables = prepare_widened_multisource_views(con, input_tables, temp_views, cfg=cfg, uid_col=uid_col)
        prior_prob = _run_prior_stage(ctx, con, aligned_tables, cfg, params, kind, link_type, uid_col, seed, saved, ckpt_file)
        settings_dict, aligned_tables, rules_to_train, blocking_rules, init_cnt = _prepare_training_linker_inputs(con, cfg, input_tables, aligned_tables, temp_views, params, kind, link_type, uid_col, prior_prob, saved)
        linker = create_splink_linker(con=con, input_tables=aligned_tables, settings=settings_dict, temp_dir=_resolve_temp_dir(store), validate_settings=False)
        total_rows = sum(su.count_table_rows(con, t, store) for t in input_tables.values())
        if kind != "prior":
            _materialize_tf_tables(con, store, linker, aligned_tables, settings_dict, params)
        if kind != "prior" and _begin(ctx, "u_estimation", 60):
            raw_u_mp = params.get("max_pairs") if kind == "u" else None
            mp, nc = min(max(1, int(raw_u_mp or 5_000_000)), 50_000_000), int(params.get("num_chunks") or (10 if total_rows > 500_000 else 1))
            estimate_u_using_random_sampling(linker, max_pairs=mp, seed=seed, num_chunks=nc)
            saved["settings_dict"] = _as_dict(linker)
            _done(ctx, "u_estimation", ckpt=(ckpt_file, saved))
        if kind not in ("u", "prior") and _begin(ctx, "em_training", 85):
            if session_charts := _run_em_sessions(ctx, linker, rules_to_train, init_cnt, total_rows, params):
                saved["session_charts"] = session_charts
            saved["settings_dict"] = _clamp_settings_probabilities(_as_dict(linker))
            _done(ctx, "em_training", ckpt=(ckpt_file, saved))
        _save_trained_model(ctx, con, store, linker, input_tables, blocking_rules, settings_dict, params, kind, seed, saved, ckpt_file)
        _finish_job(ctx, store, applied=bool(params.get("applied", True)))
        ckpt_file.unlink(missing_ok=True)
    finally:
        _cleanup_linker_cursor(con, linker, temp_views=temp_views)


def _raise_empty_label_set(lsid: str) -> None:
    raise FuseProblemError(
        422, f"Label set '{lsid}' contains 0 labels; cannot retrain.", title="Empty Label Set", code="EMPTY_LABEL_SET", remediation="Provide at least one labeled pair before retraining the model.", context={"label_set_id": lsid}
    )


def _ver_num(ver: str) -> int:
    digits = "".join(c for c in ver if c.isascii() and c.isdigit())
    return int(digits) if digits else 0


def _get_model_version(session: Session, ver: str | None) -> ModelVersion | None:
    if not ver:
        return None
    return session.get(ModelVersion, ver) or session.get(ModelVersion, canonical_model_version_id(ver))


def _latest_round_out_model(session: Session, lsid: str) -> ModelVersion | None:
    q = (
        select(ReviewRound.model_out_version)
        .where(ReviewRound.label_set_id == lsid, ReviewRound.status != "aborted", ReviewRound.model_out_version.is_not(None))
        .order_by(ReviewRound.finished_at.desc(), ReviewRound.started_at.desc(), ReviewRound.id.desc())
    )
    for out_ver in session.scalars(q):
        if (mv := _get_model_version(session, out_ver)) is not None:
            return mv
    return None


def _resolve_retrain_parent(session: Session, lsid: str, round_id: str | None) -> ModelVersion | None:
    if round_id and (rr := session.get(ReviewRound, round_id)) is not None:
        if isinstance(rr.metrics_delta_json, dict) and rr.metrics_delta_json.get("kind") == "holdout_4band":
            _raise_holdout_retrain_forbidden()
        if (in_mv := _get_model_version(session, rr.model_in_version)) is not None:
            return in_mv
    fallback = session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True))) or session.scalar(select(ModelVersion).order_by(ModelVersion.created_at.desc(), ModelVersion.version.desc()))
    round_mv = _latest_round_out_model(session, lsid)
    if round_mv is not None and (fallback is None or (round_mv.created_at, _ver_num(round_mv.version)) > (fallback.created_at, _ver_num(fallback.version))):
        return round_mv
    return fallback


def _find_em_root(session: Session, parent_ver: str | None) -> ModelVersion | None:
    if not parent_ver:
        return None
    cur = _get_model_version(session, parent_ver)
    seen: set[str] = set()
    while cur is not None and cur.kind == "labels":
        if cur.version in seen or not cur.parent_version:
            return None
        seen.add(cur.version)
        cur = _get_model_version(session, cur.parent_version)
    return cur


def _resolve_retrain_prior(store: ProjectStore, parent_ver: str | None) -> tuple[dict[str, Any] | None, float]:
    if not parent_ver:
        return None, DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
    with store.get_sqlite_session() as session:
        cur = _find_em_root(session, parent_ver)
        if cur is None:
            return None, DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
        raw_tw: float | None = cur.threshold_weight
        thr = float(raw_tw) if raw_tw is not None else DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
        return (dict(cur.settings_json) if cur.settings_json else None), thr


def _canon_quarantine_pair(sl: Any, ul: Any, sr: Any, ur: Any, only_src: str | None = None) -> tuple[str, str, str, str]:
    c_sl = _strip_src_prefix(str(sl or "").strip()).lower() or "default"
    c_sr = _strip_src_prefix(str(sr or "").strip()).lower() or "default"
    if only_src:
        c_sl = only_src if c_sl == "default" else c_sl
        c_sr = only_src if c_sr == "default" else c_sr
    ul_v, sl_v, ur_v, sr_v = _orient_label_pair(str(ul), c_sl, str(ur), c_sr)
    return (sl_v, ul_v, sr_v, ur_v)


def _extract_holdout_round_raw_pairs(session: Session, tok_srcs: set[str]) -> list[tuple[str, str, str, str]]:
    ho_ls_ids = set(session.scalars(select(LabelSet.id).where(LabelSet.kind == "holdout")).all())
    raw_pairs: list[tuple[str, str, str, str]] = []
    for rr in session.scalars(select(ReviewRound).where(ReviewRound.status != "aborted")).all():
        md = rr.metrics_delta_json if isinstance(rr.metrics_delta_json, Mapping) else {}
        if rr.label_set_id not in ho_ls_ids and md.get("kind") != "holdout_4band":
            continue
        pb = md.get("pair_band")
        tokens = [*(rr.record_ids_json or ()), *(pb.keys() if isinstance(pb, Mapping) else ())]
        for tok in tokens:
            if parsed := _parse_round_pair_token(str(tok), "default", tok_srcs):
                raw_pairs.append(parsed)
    return raw_pairs


def _collect_holdout_quarantine_pairs(session: Session, cand_rows: Sequence[Mapping[str, Any]]) -> tuple[set[tuple[str, str, str, str]], str | None]:
    ho_lbls = session.execute(text("SELECT lc.source_dataset_l, lc.unique_id_l, lc.source_dataset_r, lc.unique_id_r FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id WHERE ls.kind = 'holdout'")).all()
    tok_srcs: set[str] = {"default"}
    for r in cand_rows:
        tok_srcs.update((str(r["source_dataset_l"] or "default"), str(r["source_dataset_r"] or "default")))
    raw_pairs: list[tuple[str, str, str, str]] = []
    for sl, ul, sr, ur in ho_lbls:
        s_a, s_b = str(sl or "default"), str(sr or "default")
        tok_srcs.update((s_a, s_b))
        raw_pairs.append((s_a, str(ul), s_b, str(ur)))
    raw_pairs.extend(_extract_holdout_round_raw_pairs(session, tok_srcs))
    if not raw_pairs:
        return set(), None
    non_def = {_strip_src_prefix(s).lower() for s in (*tok_srcs, *(p[0] for p in raw_pairs), *(p[2] for p in raw_pairs)) if _strip_src_prefix(s).lower() not in ("", "default")}
    only_src = next(iter(non_def)) if len(non_def) == 1 else None
    return {_canon_quarantine_pair(sl, ul, sr, ur, only_src) for sl, ul, sr, ur in raw_pairs}, only_src


def _query_retrain_label_rows(session: Session, lsid: str) -> list[dict[str, Any]]:
    q_lbl = text(
        "SELECT unique_id_l, source_dataset_l, unique_id_r, source_dataset_r, clerical_match_score, queue_source FROM ("
        "SELECT lc.unique_id_l, lc.source_dataset_l, lc.unique_id_r, lc.source_dataset_r, lc.clerical_match_score, lc.queue_source, "
        "CASE WHEN lc.label_set_id = :lsid THEN 0 ELSE 1 END AS __prio, lc.created_at AS __created_at, lc.id AS __id, "
        "ROW_NUMBER() OVER (PARTITION BY lc.source_dataset_l, CAST(lc.unique_id_l AS TEXT), lc.source_dataset_r, CAST(lc.unique_id_r AS TEXT) "
        "ORDER BY CASE WHEN lc.label_set_id = :lsid THEN 0 ELSE 1 END ASC, lc.created_at DESC, lc.id DESC) AS __rn "
        "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id WHERE (lc.label_set_id = :lsid OR ls.kind = 'imported') AND ls.kind != 'holdout') "
        "WHERE __rn = 1 ORDER BY __prio ASC, __created_at DESC, __id DESC"
    )
    rows = session.execute(q_lbl, {"lsid": lsid}).all()
    pylist = [
        {
            "unique_id_l": str(r[0]),
            "source_dataset_l": str(r[1] or "default"),
            "unique_id_r": str(r[2]),
            "source_dataset_r": str(r[3] or "default"),
            "clerical_match_score": None if r[4] is None else float(r[4]),
            "queue_source": None if r[5] is None else str(r[5]),
        }
        for r in rows
    ]
    quarantined, only_src = _collect_holdout_quarantine_pairs(session, pylist)
    if quarantined:
        pylist = [r for r in pylist if _canon_quarantine_pair(r["source_dataset_l"], r["unique_id_l"], r["source_dataset_r"], r["unique_id_r"], only_src) not in quarantined]
    if not any(r["clerical_match_score"] is not None for r in pylist):
        _raise_empty_label_set(lsid)
    return pylist


def _load_retrain_state(store: ProjectStore, lsid: str, round_id: str | None = None) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str | None, float]:
    with store.get_sqlite_session() as session:
        ls = session.get(LabelSet, lsid)
        if ls is None:
            raise FuseProblemError(404, f"Label set '{lsid}' not found.", title="Label Set Not Found", code="LABEL_SET_NOT_FOUND", remediation="Ensure the label_set_id exists in the active project.", context={"label_set_id": lsid})
        if ls.kind == "holdout":
            _raise_holdout_retrain_forbidden()
        if not (session.scalar(select(func.count(Label.id)).where(Label.label_set_id == lsid, Label.clerical_match_score.is_not(None))) or 0):
            _raise_empty_label_set(lsid)
        pylist = _query_retrain_label_rows(session, lsid)
        mv = _resolve_retrain_parent(session, lsid, round_id)
        parent_settings = dict(mv.settings_json) if mv and mv.settings_json else None
        parent_ver = mv.version if mv else None
        parent_thr = float(mv.threshold_weight) if mv and mv.threshold_weight is not None else DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
        return pylist, parent_settings, parent_ver, parent_thr


def _strip_src_prefix(val: str) -> str:
    return re.sub(r"^(?:norm_|src_)", "", su.unquote_identifier(val).strip(), flags=re.IGNORECASE)


def _populate_label_source_maps(input_tables: dict[str, str], cfg: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:  # noqa: C901  # ponytail: split when next touched
    src_map, src_map_lower = dict[str, str](), dict[str, str]()
    for k, tbl in input_tables.items():
        ck, ct = _strip_src_prefix(k), _strip_src_prefix(tbl)
        for alias in dict.fromkeys(x for x in (k, tbl, ck, ct, *(f"{p}_{c}" for c in (ck, ct) if c for p in ("src", "norm"))) if x):
            src_map[alias] = k
            src_map_lower.setdefault(alias.lower(), k)
    for s in cfg.get("sources") or ():
        if not isinstance(s, Mapping):
            continue
        raw_names = [v.strip() for fld in ("name", "alias", "table") if isinstance(v := s.get(fld), str) and v.strip()]
        if matched_k := next((hit for rn in raw_names for c in (rn, _strip_src_prefix(rn)) if (hit := src_map.get(c) or src_map_lower.get(c.lower())) is not None), None):
            for rn in raw_names:
                cr = _strip_src_prefix(rn)
                for alias in dict.fromkeys(x for x in (rn, cr, *(f"{p}_{cr}" for p in ("src", "norm") if cr)) if x):
                    src_map.setdefault(alias, matched_k)
                    src_map_lower.setdefault(alias.lower(), matched_k)
    if len(input_tables) == 1:
        only_k = next(iter(input_tables))
        for d in (src_map, src_map_lower):
            d.setdefault("default", only_k)
            d.setdefault("", only_k)
    return src_map, src_map_lower


def _query_native_colon_uids(con: Any, target_tbl: str, col_name: str, colon_cands: list[str]) -> set[str]:
    if not colon_cands:
        return set()
    q_col = su.escape_identifier(col_name)
    rows = con.execute(f"SELECT DISTINCT CAST({q_col} AS VARCHAR) FROM {su.escape_identifier(target_tbl)} WHERE CAST({q_col} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))", [colon_cands]).fetchall()
    return {str(r[0]) for r in rows if r[0] is not None}


def _is_calibrated_threshold(mv: ModelVersion | None) -> bool:
    if mv is None or mv.threshold_weight is None:
        return False
    if abs(float(mv.threshold_weight) - DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT) > 1e-9:
        return True
    return mv.kind == "labels" or int(mv.label_count or 0) > 0 or bool((mv.settings_json or {}).get("__fuse_threshold_calibrated"))


def _resolve_parent_threshold_anchor(store: ProjectStore, parent_ver: str | None) -> float | None:
    if not parent_ver:
        return None
    with store.get_sqlite_session() as session:
        root = _find_em_root(session, parent_ver)
        return float(root.threshold_weight) if _is_calibrated_threshold(root) and root is not None else None


def _probe_source_uid_meta(con: Any, k: str, tbl: str, uid_low: str, cfg_src_uids: set[str], eff_cfg: Mapping[str, Any], aligned_tables: Mapping[str, str] | None, colon_cands: list[str]) -> tuple[str, set[str]]:
    target_tbl = str((aligned_tables or {}).get(k) or tbl)
    desc = con.execute(f"DESCRIBE {su.escape_identifier(target_tbl)}").fetchall()
    col_types = {str(r[0]).lower(): str(r[1]).upper() for r in desc}
    col_names = {str(r[0]).lower(): str(r[0]) for r in desc}
    use_uid = uid_low in col_types and ((aligned_tables is not None and k in aligned_tables) or uid_low not in cfg_src_uids)
    active_uid = uid_low if use_uid else su.resolve_unique_id_col(con, str(tbl), cfg=eff_cfg, source_name=k).lower()
    uid_type = col_types.get(active_uid, "")
    q_tbl = target_tbl if active_uid in col_names else str(tbl)
    q_col = col_names.get(active_uid, active_uid)
    return uid_type, _query_native_colon_uids(con, q_tbl, q_col, colon_cands)


def _orient_label_pair(ul_v: str, sl_v: str, ur_v: str, sr_v: str) -> tuple[str, str, str, str]:
    if (sl_v, str(ul_v)) <= (sr_v, str(ur_v)):
        return ul_v, sl_v, ur_v, sr_v
    return ur_v, sr_v, ul_v, sl_v


def _dedup_canonical_label_rows(pylist: Sequence[Mapping[str, Any]], norm_side: Any) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str, str]] = set()
    decided: list[dict[str, Any]] = []
    for r in pylist:
        ul_raw, sl_raw = norm_side(r.get("unique_id_l"), r.get("source_dataset_l"))
        ur_raw, sr_raw = norm_side(r.get("unique_id_r"), r.get("source_dataset_r"))
        ul_v, sl_v, ur_v, sr_v = _orient_label_pair(ul_raw, sl_raw, ur_raw, sr_raw)
        key = (sl_v, str(ul_v), sr_v, str(ur_v))
        if key in seen:
            continue
        seen.add(key)
        if (sc := r.get("clerical_match_score")) is not None:
            qs = r.get("queue_source")
            decided.append({"unique_id_l": ul_v, "source_dataset_l": sl_v, "unique_id_r": ur_v, "source_dataset_r": sr_v, "clerical_match_score": float(sc), "queue_source": None if qs is None else str(qs)})
    return decided


def _collect_colon_uid_candidates(pylist: Sequence[Mapping[str, Any]]) -> list[str]:
    found: set[str] = set()
    for r in pylist:
        for fld in ("unique_id_l", "unique_id_r"):
            u = str(r.get(fld) if r.get(fld) is not None else "")
            if ":" in u:
                found.add(u)
    return list(found)


def _normalize_label_side(raw_u: Any, raw_s: Any, src_map: Mapping[str, str], src_map_lower: Mapping[str, str], aliases_by_k: Mapping[str, Sequence[str]], native_colon_uids: Mapping[str, set[str]]) -> tuple[str, str]:
    rs = (str(raw_s).strip() if raw_s is not None else "") or "default"
    crs = _strip_src_prefix(rs)
    ms = src_map.get(rs) or src_map_lower.get(rs.lower()) or src_map_lower.get(crs.lower(), crs)
    u = str(raw_u if raw_u is not None else "")
    if u in native_colon_uids.get(ms, ()):
        return u, ms
    u_low = u.lower()
    for pfx in dict.fromkeys((rs, crs, ms, *(f"{p}_{ms}" for p in ("src", "norm") if ms), *aliases_by_k.get(ms, ()))):
        if pfx and u_low.startswith(f"{pfx.lower()}:"):
            return u.split(":", 1)[1], ms
    return u, ms


def _scan_sources_for_labels(
    con: Any, input_tables: Mapping[str, str], uid_low: str, cfg_src_uids: set[str], eff_cfg: Mapping[str, Any], aligned_tables: Mapping[str, str] | None, colon_cands: list[str]
) -> tuple[list[str], dict[str, set[str]]]:
    uid_types: list[str] = []
    native_colon_uids: dict[str, set[str]] = {}
    for k, tbl in input_tables.items():
        try:
            uid_type, src_colons = _probe_source_uid_meta(con, k, tbl, uid_low, cfg_src_uids, eff_cfg, aligned_tables, colon_cands)
            uid_types.append(uid_type)
            native_colon_uids[k] = src_colons
        except Exception as exc:
            if _is_cancelled_error(exc, con):
                raise
    return uid_types, native_colon_uids


def _register_labels_table(con: Any, input_tables: dict[str, str], cfg: dict[str, Any], active_settings: dict[str, Any] | None, lsid: str, pylist: list[dict[str, Any]], *, aligned_tables: Mapping[str, str] | None = None) -> str:
    cfg_uid = (active_settings or {}).get("unique_id_column_name") or cfg.get("unique_id_column_name")
    first_src, first_tbl = next(iter(input_tables.items())) if input_tables else ("", "")
    uid_col = str(cfg_uid or (su.resolve_unique_id_col(con, str(first_tbl), cfg=cfg, source_name=first_src) if input_tables else "unique_id"))
    cfg_src_uids = {str(u).strip().lower() for s in (cfg.get("sources") or ()) if isinstance(s, Mapping) and isinstance(u := s.get("unique_id_col"), str) and u.strip()}
    eff_cfg = cfg if cfg_src_uids else ({**cfg, "unique_id_column_name": cfg_uid} if cfg_uid else cfg)
    src_map, src_map_lower = _populate_label_source_maps(input_tables, cfg)
    aliases_by_k: dict[str, list[str]] = {}
    for al, target_k in src_map.items():
        aliases_by_k.setdefault(target_k, []).append(al)
    uid_types, native_colon_uids = _scan_sources_for_labels(con, input_tables, uid_col.lower(), cfg_src_uids, eff_cfg, aligned_tables, _collect_colon_uid_candidates(pylist))
    norm_rows = _dedup_canonical_label_rows(pylist, lambda ru, rs: _normalize_label_side(ru, rs, src_map, src_map_lower, aliases_by_k, native_colon_uids))
    slug = re.sub(r"[^a-zA-Z0-9_]", "_", lsid)
    labels_tbl = f"_labels_{slug}"
    raw_tbl = f"_arrow_labels_{slug}"
    schema = pa.schema([("unique_id_l", pa.string()), ("source_dataset_l", pa.string()), ("unique_id_r", pa.string()), ("source_dataset_r", pa.string()), ("clerical_match_score", pa.float64()), ("queue_source", pa.string())])
    con.register(raw_tbl, pa.Table.from_pylist(norm_rows, schema=schema))
    try:
        int_sql_type = _st.resolve_int_uid_sql_type(uid_types) if (input_tables and len(uid_types) == len(input_tables)) else None
        ul = f"TRY_CAST(unique_id_l AS {int_sql_type})" if int_sql_type is not None else "unique_id_l"
        ur = f"TRY_CAST(unique_id_r AS {int_sql_type})" if int_sql_type is not None else "unique_id_r"
        q_ul = su.escape_identifier(f"{uid_col}_l")
        q_ur = su.escape_identifier(f"{uid_col}_r")
        con.execute(f"CREATE OR REPLACE TABLE {su.escape_identifier(labels_tbl)} AS SELECT {ul} AS {q_ul}, source_dataset_l, {ur} AS {q_ur}, source_dataset_r, clerical_match_score, queue_source FROM {su.escape_identifier(raw_tbl)}")
    finally:
        with contextlib.suppress(Exception):
            con.unregister(raw_tbl)
    return labels_tbl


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


def _write_rescored_pool(con: Any, linker: Any, prev: Path, nxt: Path, round_id: str, lt: str | None, has_sidecar: bool, seed: int) -> bool:
    try:
        score_pool_pairs(linker, prev, nxt, threshold_match_weight=None, overwrite=True)
        out_ok = nxt.is_file() and su.is_valid_parquet(nxt)
    except Exception as err:
        if _is_cancelled_error(err, con):
            raise
        logger.warning("Failed rescoring review pool %s -> %s for round %s: %s", prev, nxt, round_id, err)
        return False
    if out_ok and has_sidecar and lt is not None:
        write_pool_link_type(nxt, lt, seed=seed)
    return out_ok


def _rescore_round_pool(con: Any, linker: Any, prev: Path, nxt: Path, round_id: str, lt: str | None, has_sidecar: bool, thr_w: float, *, prev_thr: float | None = None, seed: int = 42) -> tuple[int | None, float | None]:
    if not _write_rescored_pool(con, linker, prev, nxt, round_id, lt, has_sidecar, seed):
        return None, None
    if not (_parquet_has_rows(prev) and _parquet_has_rows(nxt)):
        return None, None
    try:
        return compute_pool_flip_rate(con, prev, nxt, threshold_weight=thr_w, prev_threshold_weight=prev_thr)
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
        in_mv = _get_model_version(session, in_ver)
        in_bhash = in_mv.blocking_hash if in_mv and in_mv.blocking_hash not in ("", "0000000000000000", "initial") else ""
        in_mv_lt = (in_mv.settings_json or {}).get("link_type") if in_mv else None
        in_thr = float(in_mv.threshold_weight) if in_mv and in_mv.threshold_weight is not None else None
        return in_ver, in_bhash, in_mv_lt, in_thr


def _find_round_prev_pool(pool_dir: Path, in_ver: str) -> Path | None:
    cands = [pool_dir / name for v in _version_dir_candidates(in_ver) for name in (f"review_pool_{v}.parquet", f"{v}.parquet")]
    return next((p for p in cands if p.is_file() and su.is_valid_parquet(p)), None)


def _rescore_round_if_eligible(
    con: Any, store: ProjectStore, linker: Any, round_id: str, in_meta: tuple[str | None, str, Any, float | None], version: str, thr_w: float, prev_thr: float | None, seed: int | None
) -> tuple[int | None, float | None]:
    in_ver, in_bhash, in_mv_lt, in_thr = in_meta
    if store.in_memory or not store.pairs_dir.exists() or linker is None or not in_ver:
        return None, None
    cfg = store.read_config() if hasattr(store, "read_config") else {}
    bhash = str(cfg.get("active_blocking_hash") or in_bhash or "")
    if not bhash or (prev := _find_round_prev_pool(store.pairs_dir / bhash / "pool", in_ver)) is None:
        return None, None
    raw_lt = getattr(getattr(linker, "_settings_obj", None), "_link_type", None)
    lt = su.normalize_link_mode(raw_lt) if raw_lt else None
    prev_lt, has_sidecar = _prev_pool_link_type(prev, in_mv_lt)
    if prev_lt is not None and lt is not None and prev_lt != lt:
        return None, None
    c_out = canonical_model_version_id(version)
    nxt = prev.parent / f"{'review_pool_' if prev.name.startswith('review_pool_') else ''}{c_out}.parquet"
    eff_prev_thr = prev_thr if prev_thr is not None else in_thr
    eff_seed = su.resolve_project_seed(cfg, seed)
    return _rescore_round_pool(con, linker, prev, nxt, round_id, lt, has_sidecar, thr_w, prev_thr=eff_prev_thr, seed=eff_seed)


def _persist_completed_round(store: ProjectStore, round_id: str, version: str, flips: int | None, flip_rate: float | None, *, pos_cnt: int | None = None, neg_cnt: int | None = None) -> None:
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


def _update_round_on_retrain(con: Any, store: ProjectStore, linker: Any, round_id: str, version: str, thr_w: float, *, prev_thr: float | None = None, seed: int | None = None, pos_cnt: int | None = None, neg_cnt: int | None = None) -> None:
    if (in_meta := _load_round_in_meta(store, round_id)) is None:
        return
    flips, flip_rate = _rescore_round_if_eligible(con, store, linker, round_id, in_meta, version, thr_w, prev_thr, seed)
    _persist_completed_round(store, round_id, version, flips, flip_rate, pos_cnt=pos_cnt, neg_cnt=neg_cnt)


def _resolve_retrain_link_type(cfg: dict[str, Any], input_tables: dict[str, str], link_type: Any) -> Any:
    if len(input_tables) >= 2 and su.normalize_link_mode(link_type) in ("dedupe", "dedupe_only"):
        lt_src: dict[str, Any] = cfg
    else:
        lt_src = {"link_mode": link_type or cfg.get("link_mode", "dedupe_only")}
    return su.resolve_link_type(lt_src, len(input_tables))


def _strip_unfixed_m_probs(comparisons: Any) -> list[Any]:
    if not isinstance(comparisons, list):
        return []
    out: list[Any] = []
    for comp in copy.deepcopy(comparisons):
        if isinstance(comp, dict) and isinstance(lvs := comp.get("comparison_levels"), list):
            for lv in lvs:
                if isinstance(lv, dict) and not lv.get("fix_m_probability"):
                    lv.pop("m_probability", None)
        out.append(comp)
    return out


def _default_retrain_settings_dict(con: Any, cfg: dict[str, Any], input_tables: dict[str, str], params: dict[str, Any], uid_col: str, fallback_settings: Mapping[str, Any] | None) -> dict[str, Any]:
    fb = fallback_settings or {}
    blocking_rules = [b for r in (cfg.get("blocking") or []) for b in bc.expand_blocking_rule(r)] or list(fb.get("blocking_rules_to_generate_predictions") or [])
    cmps = copy.deepcopy(cfg.get("comparisons")) if cfg.get("comparisons") else _strip_unfixed_m_probs(params.get("comparisons") or fb.get("comparisons"))
    return {"link_type": su.resolve_link_type(cfg, len(input_tables)), "unique_id_column_name": uid_col, "blocking_rules_to_generate_predictions": blocking_rules, "comparisons": cmps}


def _build_retrain_settings(
    con: Any, cfg: dict[str, Any], input_tables: dict[str, str], params: dict[str, Any], saved: dict[str, Any], active_settings: dict[str, Any] | None, *, fallback_settings: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    first_src, first_tbl = next(iter(input_tables.items()))
    fb_uid = (fallback_settings or {}).get("unique_id_column_name")
    uid_col = str(params.get("unique_id_column_name") or fb_uid or cfg.get("unique_id_column_name") or su.resolve_unique_id_col(con, first_tbl, cfg=cfg, source_name=first_src))
    if "settings_dict" in saved:
        settings_dict = dict(saved["settings_dict"])
    elif active_settings:
        settings_dict = copy.deepcopy(dict(active_settings))
    else:
        settings_dict = _default_retrain_settings_dict(con, cfg, input_tables, params, uid_col, fallback_settings)
    if not settings_dict.get("unique_id_column_name"):
        settings_dict["unique_id_column_name"] = uid_col
    settings_dict.pop("__fuse_splink_version", None)
    settings_dict["link_type"] = _resolve_retrain_link_type(cfg, input_tables, settings_dict.get("link_type"))
    if not settings_dict.get("comparisons"):
        raise ValueError("Comparisons are required for retrain_round job.")
    return settings_dict


def _rec_at_threshold(recs: Sequence[Mapping[str, Any]], thr_w: float) -> Mapping[str, Any]:
    above = [r for r in recs if sanitize_float(r.get("truth_threshold", thr_w)) >= thr_w - 1e-6]
    if above:
        return min(above, key=lambda r: sanitize_float(r.get("truth_threshold", thr_w)))
    p = sanitize_float(recs[0].get("p", 0.0)) if recs else 0.0
    n = sanitize_float(recs[0].get("n", 0.0)) if recs else 0.0
    return {"truth_threshold": thr_w, "f1": 0.0, "precision": 0.0, "recall": 0.0, "f0_5": 0.0, "f2": 0.0, "phi": 0.0, "accuracy": n / (p + n) if (p + n) > 0.0 else 0.0}


def _drop_linker_only(con: Any, linker: Any) -> None:
    if linker is None:
        return
    raw_con = getattr(con, "_raw", con)
    if isinstance(itd := getattr(linker, "_input_tables_dict", None), dict):
        with contextlib.suppress(Exception):
            drop_sdfs(*itd.values(), force=True, evict_linker=linker)
    with contextlib.suppress(Exception):
        drop_created_tables(raw_con, linker)


def _compute_parent_baseline_f1(
    con: Any,
    store: ProjectStore,
    aligned_tables: Mapping[str, str],
    cfg: dict[str, Any],
    input_tables: dict[str, str],
    params: dict[str, Any],
    linker: Any,
    labels_tbl: str,
    parent_settings: dict[str, Any] | None,
    prior_settings: dict[str, Any] | None,
    parent_thr: float,
) -> float | None:
    if not parent_settings or parent_settings == prior_settings:
        in_recs = _st.evaluate_thresholds_from_labels(linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1)
        return sanitize_float(_rec_at_threshold(in_recs, parent_thr).get("f1", 0.0)) if in_recs else None
    p_linker: Any = None
    try:
        p_sdict = _build_retrain_settings(con, cfg, input_tables, params, {}, parent_settings)
        p_linker = create_splink_linker(con=con, input_tables=aligned_tables, settings=p_sdict, temp_dir=_resolve_temp_dir(store), validate_settings=False)
        with contextlib.suppress(Exception):
            materialize_tf_tables(con, p_linker, list(aligned_tables.values()), cache_dir=None if getattr(store, "in_memory", False) else store.cache_dir, force=False)
        in_recs = _st.evaluate_thresholds_from_labels(p_linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1)
        return sanitize_float(_rec_at_threshold(in_recs, parent_thr).get("f1", 0.0)) if in_recs else None
    finally:
        _drop_linker_only(con, p_linker)


def _snapshot_linker_u(linker: Any) -> list[Any]:
    comps = list(getattr(getattr(linker, "_settings_obj", None), "comparisons", None) or ())
    nn_list = [[lv for lv in getattr(c, "comparison_levels", ()) if not getattr(lv, "is_null_level", False)] for c in comps]
    saved_u, _ = _st._snapshot_level_priors(nn_list, "u")
    return saved_u


def _u_update_improves_calibration(before: Mapping[str, float] | None, after: Mapping[str, float] | None) -> bool:
    if before is None or after is None:
        return False
    return after["brier"] <= before["brier"] - 1e-4 and after["pr_auc"] >= before["pr_auc"] - 1e-6 and after["max_f1"] >= before["max_f1"] - 1e-6


def _retrain_update_u_gated(linker: Any, labels_tbl: str, *, has_pos: bool) -> None:
    saved_u = _snapshot_linker_u(linker)
    summary = estimate_u_from_pairwise_labels(linker, labels_table_name=labels_tbl, enable_u_learning=True)
    if not summary or not any(bool(v.get("updated")) for v in summary.values()):
        return
    if not has_pos:
        _st._restore_level_priors(saved_u, "u")
        return
    try:
        after = _st.evaluate_labeled_calibration(linker, labels_tbl)
        saved_after = _snapshot_linker_u(linker)
        _st._restore_level_priors(saved_u, "u")
        before = _st.evaluate_labeled_calibration(linker, labels_tbl)
        if _u_update_improves_calibration(before, after):
            _st._restore_level_priors(saved_after, "u")
    except Exception:
        _st._restore_level_priors(saved_u, "u")
        raise


def _retrain_estimate_m_stage(
    ctx: JobContext, linker: Any, labels_tbl: str, lcnt: int, has_pos: bool, parent_ver: Any, prior_thr: float, saved: dict[str, Any], ckpt_file: Path, *, has_neg: bool = False, enable_u_learning: bool = False, baseline_fn: Any = None
) -> None:
    if not _begin(ctx, "estimate_m", 60):
        return
    if "baseline_f1" not in saved:
        with contextlib.suppress(Exception):
            if baseline_fn is not None:
                if (bf1 := baseline_fn()) is not None:
                    saved["baseline_f1"] = bf1
            elif in_recs := _st.evaluate_thresholds_from_labels(linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1):
                saved["baseline_f1"] = sanitize_float(_rec_at_threshold(in_recs, prior_thr).get("f1", 0.0))
    if has_pos:
        estimate_m_from_pairwise_labels(linker, labels_table_name=labels_tbl)
    if has_neg and enable_u_learning:
        _retrain_update_u_gated(linker, labels_tbl, has_pos=has_pos)
    saved.setdefault("parent_version", parent_ver)
    saved.setdefault("threshold_weight", round(prior_thr, 1))
    saved["settings_dict"] = _as_dict(linker)
    _done(ctx, "estimate_m", lcnt, ckpt=(ckpt_file, saved))


def _clamp_shrunk_threshold(recs: Sequence[Mapping[str, Any]], raw_thr: float, candidate: float) -> float:
    pos_rows = [r for r in recs if sanitize_float(r.get("tp", 0.0)) > 0.0] or [r for r in recs if sanitize_float(r.get("f1", 0.0)) > 0.0]
    max_pos = max((sanitize_float(r.get("truth_threshold", raw_thr)) for r in pos_rows), default=raw_thr)
    sep_rows = [r for r in recs if sanitize_float(r.get("tn", 0.0)) > 0.0]
    min_sep = min(raw_thr, min(sanitize_float(r.get("truth_threshold", raw_thr)) for r in sep_rows)) if sep_rows else min(raw_thr, max_pos)
    hi = math.floor((max_pos + 1e-6) * 10.0) / 10.0
    lo = math.ceil((min_sep - 1e-6) * 10.0) / 10.0
    return max(lo, min(hi, candidate)) if lo <= hi else min(hi, round(raw_thr, 1))


def _select_retrain_threshold_metrics(recs: Sequence[Mapping[str, Any]], pos_cnt: int, neg_cnt: int, parent_thr: float, thr_w: float, saved: dict[str, Any], *, anchor_thr: float | None = None) -> tuple[dict[str, float], float]:
    best = max(recs, key=lambda r: (sanitize_float(r.get("f1", 0.0)), sanitize_float(r.get("accuracy", 0.0)), sanitize_float(r.get("truth_threshold", parent_thr))))
    has_enough = pos_cnt >= 2 and neg_cnt >= 2
    if has_enough and sanitize_float(best.get("f1", 0.0)) > 0.0:
        raw_thr = sanitize_float(best.get("truth_threshold", parent_thr))
        if anchor_thr is not None:
            w_shr = min(1.0, (pos_cnt + neg_cnt) / 50.0)
            cand = round(anchor_thr + w_shr * (raw_thr - anchor_thr), 1)
        else:
            cand = round(raw_thr, 1)
        thr_w = _clamp_shrunk_threshold(recs, raw_thr, cand)
    chosen = _rec_at_threshold(recs, thr_w)
    raw_mcc = chosen.get("mcc") if chosen.get("mcc") is not None else chosen.get("phi", 0.0)
    metrics = {k: sanitize_float(chosen.get(k, 0.0)) for k in ("f1", "precision", "recall", "accuracy", "f0_5", "f2")}
    metrics["mcc"] = sanitize_float(raw_mcc)
    metrics["pr_auc"] = _st.compute_pr_auc([dict(r) for r in recs if r.get("truth_threshold") is not None])
    if _is_finite_num(bf1 := saved.get("baseline_f1")):
        metrics["baseline_f1"] = sanitize_float(bf1)
    return metrics, thr_w


def _retrain_evaluate_thresholds_stage(
    ctx: JobContext, linker: Any, labels_tbl: str, lcnt: int, pos_cnt: int, neg_cnt: int, parent_thr: float, saved: dict[str, Any], ckpt_file: Path, *, anchor_thr: float | None = None
) -> tuple[dict[str, float], float]:
    metrics: dict[str, float] = saved.get("metrics_dict", {"f1": 0.0, "precision": 0.0, "recall": 0.0})
    thr_w = round(float(saved.get("threshold_weight", parent_thr)), 1)
    if not _begin(ctx, "evaluate_thresholds", 85):
        return metrics, thr_w
    recs = _st.evaluate_thresholds_from_labels(linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1)
    if recs:
        metrics, thr_w = _select_retrain_threshold_metrics(recs, pos_cnt, neg_cnt, parent_thr, thr_w, saved, anchor_thr=anchor_thr)
        saved.update(metrics_dict=metrics, threshold_weight=thr_w)
        _done(ctx, "evaluate_thresholds", lcnt, ckpt=(ckpt_file, saved))
    else:
        _done(ctx, "evaluate_thresholds", lcnt, ckpt=None)
    return metrics, thr_w


def _retrain_save_model_stage(
    ctx: JobContext,
    con: Any,
    store: ProjectStore,
    linker: Any,
    input_tables: dict[str, str],
    aligned_tables: dict[str, str],
    cfg: dict[str, Any],
    settings_dict: dict[str, Any],
    lsid: Any,
    lcnt: int,
    seed: int,
    parent_ver: Any,
    thr_w: float,
    metrics: dict[str, float],
    saved: dict[str, Any],
    ckpt_file: Path,
    *,
    applied: bool = False,
) -> None:
    if not _begin(ctx, "save_model", 95):
        return
    if not (out_ver := str(saved.get("model_version") or "")):
        _st.clamp_linker_probabilities(linker)
        meta = {
            "kind": "labels",
            "parent_version": saved.get("parent_version", parent_ver),
            "blocking_hash": _model_blocking_hash(con, input_tables, _retrain_blocking_rules(con, aligned_tables, cfg, settings_dict)),
            "label_set_id": lsid,
            "label_count": lcnt,
            "threshold_weight": thr_w,
            "applied": applied,
            "description": f"Retrained model with label set {lsid} (seed={seed})",
            "seed": seed,
            "metrics": metrics,
        }
        mv = save_model_version(None, store, _clamp_settings_probabilities(_as_dict(linker)), meta)
        out_ver = mv.version
        saved.update(model_version=out_ver, threshold_weight=thr_w)
    _done(ctx, "save_model", lcnt, ckpt=(ckpt_file, saved))


def _count_registered_labels(con: Any, labels_tbl: str, lsid: str) -> tuple[int, int, int]:
    row = con.execute(f"SELECT COUNT(*) FILTER (WHERE clerical_match_score = 1.0), COUNT(*) FILTER (WHERE clerical_match_score = 0.0), COUNT(*) FROM {su.escape_identifier(labels_tbl)}").fetchone() or (0, 0, 0)
    pos_cnt = int(row[0] or 0)
    neg_cnt = int(row[1] or 0)
    decided_cnt = int(row[2] or 0)
    if pos_cnt + neg_cnt == 0:
        _raise_empty_label_set(lsid)
    return pos_cnt, neg_cnt, decided_cnt


def run_retrain_round_job(ctx: JobContext) -> None:
    ctx.check_cancelled()
    store = ctx.store
    params = dict(getattr(ctx, "params", {}) or {})
    if not (lsid := params.get("label_set_id")):
        raise ValueError("label_set_id is required for retrain_round job.")
    rid = str(params["round_id"]) if params.get("round_id") is not None else None
    pylist, parent_settings, parent_ver, parent_thr = _load_retrain_state(store, str(lsid), round_id=rid)
    prior_settings, prior_thr = _resolve_retrain_prior(store, parent_ver)
    eff_prior_thr = prior_thr if prior_settings is not None else parent_thr
    anchor_thr = _resolve_parent_threshold_anchor(store, parent_ver)
    enable_u = bool(params.get("enable_u_learning", False))
    con: Any = None
    linker: Any = None
    labels_tbl: str | None = None
    temp_views: list[str] = []
    try:
        con, cfg, seed, input_tables, ckpt_file, saved = _init_env(ctx, params, "retrain_ckpt", "retrain_round job")
        settings_dict = _build_retrain_settings(con, cfg, input_tables, params, saved, prior_settings, fallback_settings=parent_settings)
        aligned_tables = prepare_widened_multisource_views(con, input_tables, temp_views, cfg=cfg, uid_col=settings_dict.get("unique_id_column_name"))
        labels_tbl = _register_labels_table(con, input_tables, cfg, settings_dict, str(lsid), pylist, aligned_tables=aligned_tables)
        pos_cnt, neg_cnt, lcnt = _count_registered_labels(con, labels_tbl, str(lsid))
        linker = create_splink_linker(con=con, input_tables=aligned_tables, settings=settings_dict, temp_dir=_resolve_temp_dir(store), validate_settings=False)
        with contextlib.suppress(Exception):
            materialize_tf_tables(con, linker, list(aligned_tables.values()), cache_dir=None if getattr(store, "in_memory", False) else store.cache_dir, force=False)

        def _bf1() -> float | None:
            return _compute_parent_baseline_f1(con, store, aligned_tables, cfg, input_tables, params, linker, labels_tbl, parent_settings, prior_settings, parent_thr)

        _retrain_estimate_m_stage(ctx, linker, labels_tbl, lcnt, pos_cnt > 0, parent_ver, eff_prior_thr, saved, ckpt_file, has_neg=neg_cnt > 0, enable_u_learning=enable_u, baseline_fn=_bf1)
        metrics, thr_w = _retrain_evaluate_thresholds_stage(ctx, linker, labels_tbl, lcnt, pos_cnt, neg_cnt, eff_prior_thr, saved, ckpt_file, anchor_thr=anchor_thr)
        applied = bool(params["applied"]) if "applied" in params else not bool(rid)
        _retrain_save_model_stage(ctx, con, store, linker, input_tables, aligned_tables, cfg, settings_dict, lsid, lcnt, seed, parent_ver, thr_w, metrics, saved, ckpt_file, applied=applied)
        out_ver = str(saved.get("model_version") or parent_ver or "")
        if rid and out_ver and _begin(ctx, "update_round", 98):
            _st.clamp_linker_probabilities(linker)
            _update_round_on_retrain(con, store, linker, rid, out_ver, thr_w, prev_thr=parent_thr, seed=seed, pos_cnt=pos_cnt, neg_cnt=neg_cnt)
            _done(ctx, "update_round", lcnt)
        _finish_job(ctx, store, backup=True, applied=applied)
        ckpt_file.unlink(missing_ok=True)
    finally:
        _cleanup_linker_cursor(con, linker, labels_tbl, temp_views=temp_views)


def _version_dir_candidates(version: str) -> list[str]:
    cver = canonical_model_version_id(version)
    digits = cver.removeprefix("v")
    extra = [f"v{int(digits)}", f"v{int(digits):04d}"] if digits.isascii() and digits.isdigit() else []
    return list(dict.fromkeys([cver, version, *extra]))


def _valid_parquets_in_dir(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(f.resolve() for f in directory.glob("*.parquet") if f.is_file() and su.is_valid_parquet(f))


def discover_holdout_pair_files(con: Any, store: ProjectStore, mv: ModelVersion | None, cfg: Mapping[str, Any]) -> tuple[str, list[Path], list[Path]]:
    base_dir = store.project_dir if not getattr(store, "in_memory", False) else getattr(store, "_in_memory_base_dir", None)
    if base_dir is None or mv is None:
        return "", [], []
    input_tables = su.resolve_input_tables(con, dict(cfg))
    raw_rules = cfg.get("blocking") or (mv.settings_json or {}).get("blocking_rules_to_generate_predictions") or []
    expanded = [b for r in raw_rules for b in bc.expand_blocking_rule(r)]
    rules = bc.filter_rules_for_tables(con, list(input_tables.values()), expanded) if input_tables else []
    bhash = compute_blocking_hash(con, input_tables, rules) if (input_tables and rules) else str(cfg.get("active_blocking_hash") or mv.blocking_hash or "")
    if not bhash or bhash in ("initial", "0000000000000000"):
        return "", [], []
    pbase = Path(base_dir) / "pairs" / bhash
    bfiles = _valid_parquets_in_dir(pbase / "blocked")
    sfiles = next((vf for v in _version_dir_candidates(mv.version) if (vf := _valid_parquets_in_dir(pbase / "scored" / v))), [])
    return bhash, bfiles, sfiles


def _resolve_holdout_uid_and_source(cfg: Mapping[str, Any], input_tables: Mapping[str, str], mv: ModelVersion | None) -> tuple[str | None, str]:
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    src_uids = [str(u).strip() for s in srcs if isinstance(u := s.get("unique_id_col"), str) and u.strip()]
    mv_uid = str((mv.settings_json or {}).get("unique_id_column_name") or "").strip() if mv else ""
    cfg_uid = str(cfg.get("unique_id_column_name") or "").strip()
    pref_uid = mv_uid or cfg_uid or (src_uids[0] if len(set(src_uids)) == 1 and src_uids else None)
    single_src = su.resolve_link_type(dict(cfg), max(1, len(input_tables) or len(srcs))) == "dedupe_only"
    if single_src:
        first_src = str(srcs[0].get("name") or "") if srcs else (next(iter(input_tables.keys()), "default"))
        return pref_uid, (first_src.strip() or "default")
    return pref_uid, "default"


def _known_token_sources(cfg: Mapping[str, Any] | None = None, input_tables: Mapping[str, str] | None = None, extra: Iterable[str] = ()) -> set[str]:
    names: set[str] = {"default"}
    src_vals = [str(s[k]) for s in ((cfg or {}).get("sources") or ()) if isinstance(s, Mapping) for k in ("name", "alias", "table") if s.get(k)]
    tbl_vals = [*(input_tables.keys() if input_tables else ()), *(input_tables.values() if input_tables else ())]
    for raw in (*src_vals, *tbl_vals, *extra):
        if s := str(raw).strip():
            cs = su.canonical_source_name(s)
            names.update((s, cs, f"src_{cs}", f"norm_{cs}"))
    return names


def _match_source_prefixed_token(raw_tok: str, srcs: list[str]) -> tuple[str, str, str, str] | None:
    for sl in srcs:
        if not (m_sl := re.match(rf"(?i)(?P<sl>{re.escape(sl)}):(?P<rest>.+)\Z", raw_tok, re.DOTALL)):
            continue
        rest = m_sl.group("rest")
        for sr in srcs:
            for m_sr in re.finditer(rf"(?i)(?=:(?P<sr>{re.escape(sr)}):)", rest):
                pos = m_sr.start()
                actual_sr = m_sr.group("sr")
                ul = rest[:pos]
                ur = rest[pos + 2 + len(actual_sr) :]
                if ul and ur:
                    return (m_sl.group("sl"), ul, actual_sr, ur)
    return None


def _fallback_colon_token(p_col: list[str], default_src: str) -> tuple[str, str, str, str] | None:
    if len(p_col) > 4 and p_col[0] and p_col[0] in p_col[2:]:
        k = p_col.index(p_col[0], 2)
        u_l = ":".join(p_col[1:k])
        u_r = ":".join(p_col[k + 1 :])
        return (p_col[0], u_l, p_col[k], u_r) if u_l and u_r else None
    if len(p_col) == 4 and p_col[1] and p_col[3]:
        return (p_col[0] or default_src, p_col[1], p_col[2] or default_src, p_col[3])
    if len(p_col) == 2 and p_col[0] and p_col[1]:
        return (default_src, p_col[0], default_src, p_col[1])
    return None


def _parse_round_pair_token(raw_tok: str, default_src: str, known_sources: Iterable[str] | None = None) -> tuple[str, str, str, str] | None:
    if ":::" in raw_tok:
        p = raw_tok.split(":::", 3)
        return (p[0] or default_src, p[1], p[2] or default_src, p[3]) if len(p) == 4 and p[1] and p[3] else None
    eff_srcs = _known_token_sources(extra=(default_src, *(known_sources or ())))
    if hit := _match_source_prefixed_token(raw_tok, sorted((s for s in eff_srcs if s), key=len, reverse=True)):
        return hit
    p_col = raw_tok.split(":")
    if len(p_col) in (2, 3) and p_col[0].lower() in {s.lower() for s in eff_srcs}:
        return None
    return _fallback_colon_token(p_col, default_src)


def _collect_non_holdout_seen_pairs(store: ProjectStore, default_src: str, *, known_sources: Iterable[str] | None = None) -> list[tuple[str, str, str, str]]:
    out: set[tuple[str, str, str, str]] = set()
    cfg = store.read_config() if hasattr(store, "read_config") else {}
    tok_srcs = _known_token_sources(cfg, extra=(default_src, *(known_sources or ())))

    def _add(sl: str, ul: str, sr: str, ur: str) -> None:
        s_a = str(sl or "default")
        u_a = str(ul)
        s_b = str(sr or "default")
        u_b = str(ur)
        out.add((s_a, u_a, s_b, u_b))
        if default_src != "default" and s_a == "default" and s_b == "default":
            out.add((default_src, u_a, default_src, u_b))
        elif default_src != "default" and s_a == default_src and s_b == default_src:
            out.add(("default", u_a, "default", u_b))

    with store.get_sqlite_session() as s:
        non_ho = select(LabelSet.id).where(LabelSet.kind != "holdout")
        for sl, ul, sr, ur in s.execute(select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r).where(Label.label_set_id.in_(non_ho)).distinct()).all():
            s_l_str = str(sl or "default")
            s_r_str = str(sr or "default")
            tok_srcs.update((s_l_str, s_r_str))
            _add(s_l_str, str(ul), s_r_str, str(ur))
        for (rids,) in s.execute(select(ReviewRound.record_ids_json).where(ReviewRound.label_set_id.in_(non_ho), ReviewRound.status != "aborted")).all():
            for tok in rids or ():
                if parsed := _parse_round_pair_token(str(tok), default_src, tok_srcs):
                    _add(*parsed)
    return sorted(out)


def _fallback_cfg_source_count(s: Mapping[str, Any], key: str, get_count: Any) -> int | None:
    rc = s.get("row_count")
    if isinstance(rc, (int, float)) and not isinstance(rc, bool) and int(rc) >= 0:
        return int(rc)
    if not callable(get_count):
        return None
    for cand in (str(s.get("table") or ""), f"norm_{key}", f"src_{key}", key):
        if cand and (v := get_count(cand)) is not None and int(v) >= 0:
            return int(v)
    return None


def _compute_source_row_counts(con: Any, store: ProjectStore, cfg: Mapping[str, Any], input_tables: Mapping[str, str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for src_name, tbl_name in input_tables.items():
        if key := su.canonical_source_name(src_name).lower():
            with contextlib.suppress(Exception):
                counts[key] = int(su.count_table_rows(con, tbl_name, store))
    gc = getattr(store, "get_table_count", None)
    for s in cfg.get("sources") or ():
        if not isinstance(s, Mapping):
            continue
        key = su.canonical_source_name(str(s.get("name") or s.get("table") or "").strip()).lower()
        if key and key not in counts and (fb := _fallback_cfg_source_count(s, key, gc)) is not None:
            counts[key] = fb
    return counts


def persist_holdout_sample_round(
    con: Any, store: ProjectStore, *, label_set_id: str, model_version: str, blocked_src: Any, scored_src: Any, cutpoints: Sequence[float] = (-4.0, 0.0, 4.0), n_per_band: int = 250, seed: int = 42, blocking_hash: str = ""
) -> tuple[ReviewRound, dict[str, Any]]:
    cfg = store.read_config()
    input_tables = su.resolve_input_tables(con, cfg)
    mv = store.get_active_or_latest_model(model_version)
    pref_uid, default_src = _resolve_holdout_uid_and_source(cfg, input_tables, mv)
    eff_bhash = blocking_hash or discover_holdout_pair_files(con, store, mv, cfg)[0]
    source_row_counts = _compute_source_row_counts(con, store, cfg, input_tables)
    seen_pairs = _collect_non_holdout_seen_pairs(store, default_src, known_sources=_known_token_sources(cfg, input_tables, (default_src,)))
    res = sample_holdout_bands(con, blocked_src, scored_src, cutpoints=cutpoints, n_per_band=n_per_band, seed=seed, seen_pairs=seen_pairs or None, preferred_uid=pref_uid, default_source=default_src)
    if not res["record_ids"]:
        raise FuseProblemError(
            422, "No blocked candidate pairs available to build holdout measuring sample.", title="Empty Holdout Pool", code="EMPTY_HOLDOUT_POOL", remediation="Relax blocking rules so candidate pairs are generated before sampling."
        )
    rr_id = _uuid7_str()
    if not getattr(store, "in_memory", False):
        materialize_holdout_candidates(con, res["pairs"], store.project_dir / "review" / f"round_{rr_id}_candidates.parquet", preferred_uid=pref_uid)
    metrics_delta = {
        "kind": "holdout_4band",
        "cutpoints": res["cutpoints"],
        "n_per_band": int(n_per_band),
        "seed": int(seed),
        "blocking_hash": eff_bhash,
        "source_row_counts": source_row_counts,
        "N_h": res["N_h"],
        "n_sampled": res["n_sampled"],
        "pair_band": res["pair_band"],
    }

    @retriable_uow()
    def _save() -> ReviewRound:
        cm = store.uow if hasattr(store, "uow") else store.get_sqlite_session
        with cm() as s:
            ho_ls_ids = list(s.scalars(select(LabelSet.id).where(LabelSet.kind == "holdout")))
            if ho_ls_ids:
                for stale_rr in s.scalars(select(ReviewRound).where(ReviewRound.label_set_id.in_(ho_ls_ids), ReviewRound.status == "in_progress")):
                    stale_rr.status = "aborted"
                    s.add(stale_rr)
            rr = ReviewRound(id=rr_id, label_set_id=label_set_id, model_in_version=model_version, status="in_progress", record_ids_json=res["record_ids"], metrics_delta_json=metrics_delta, started_at=datetime.now(UTC))
            s.add(rr)
            return rr

    return _save(), res


def _child_job_ctx(ctx: JobContext, sub_kind: str, sub_params: dict[str, Any]) -> JobContext:
    cls = type(ctx)
    return cls(job_id=ctx.job_id, kind=sub_kind, params=sub_params, store=ctx.store, cancel_flag=ctx.cancel_flag, _active_cursors=ctx._active_cursors, _cursor_lock=ctx._cursor_lock)


def run_holdout_benchmark_job(ctx: JobContext) -> None:
    ctx.check_cancelled()
    store, params = ctx.store, dict(getattr(ctx, "params", {}) or {})
    ls_id = str(params["label_set_id"])
    req_mv = str(params["model_version"]) if params.get("model_version") else None
    cuts = [float(x) for x in (params.get("cutpoints") or (-4.0, 0.0, 4.0))]
    per_band = int(params.get("n_per_band") or 250)
    seed = su.resolve_project_seed(store.read_config(), params.get("seed"))
    if store.get_active_or_latest_model(req_mv) is None:
        run_training_job(_child_job_ctx(ctx, "train_em", {"kind": "em", "seed": seed}))
    mv = store.get_active_or_latest_model(req_mv)
    if mv is None:
        raise FuseProblemError(409, "No trained model available after EM training.", title="Model Missing", code="MODEL_NOT_FOUND", remediation="Train an EM model before generating a holdout sample.")
    con = ctx.get_duckdb_cursor()
    try:
        _, bfiles, sfiles = discover_holdout_pair_files(con, store, mv, store.read_config())
    finally:
        with contextlib.suppress(Exception):
            con.close()
    if not bfiles or not sfiles:
        run_predict_job(_child_job_ctx(ctx, "score_full", {"mode": "full", "model_version": mv.version, "score_floor": min(-4.0, cuts[0]), "seed": seed}))
    con = ctx.get_duckdb_cursor()
    try:
        ctx.check_cancelled()
        bhash, bfiles, sfiles = discover_holdout_pair_files(con, store, mv, store.read_config())
        b_src: Any = bfiles or ("blocked_pairs" if su.table_exists(con, "blocked_pairs") else None)
        s_src: Any = sfiles or "scored_pairs"
        persist_holdout_sample_round(con, store, label_set_id=ls_id, model_version=mv.version, blocked_src=b_src, scored_src=s_src, cutpoints=cuts, n_per_band=per_band, seed=seed, blocking_hash=bhash)
        ctx.report_progress(100, 100)
    finally:
        with contextlib.suppress(Exception):
            con.close()


def _raw_finite_prob(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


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
    if (l_lvl.get("is_null_level") or r_lvl.get("is_null_level")) and m_l_raw is None and m_r_raw is None and u_l_raw is None and u_r_raw is None:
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
        col = str(comp.get("output_column_name") or comp.get("column_name") or comp.get("col_name") or comp.get("column") or f"comparison_{idx}").strip()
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


def compute_model_parameter_diffs(left_settings: Mapping[str, Any] | None, right_settings: Mapping[str, Any] | None) -> dict[str, Any]:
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
    comp_diffs = [{"column": col, "levels": lv_diffs} for col in dict.fromkeys([*l_comps, *r_comps]) if (lv_diffs := _diff_comparison_levels(l_comps.get(col, []), r_comps.get(col, [])))]
    if comp_diffs:
        out["comparisons"] = comp_diffs
    return out
