"""Unsupervised EM training, random-sampling u estimation, prior estimation, and TF override runner."""

from __future__ import annotations

import contextlib
import json
import logging
import re
import sys
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from sqlglot import exp

import fused_engine.splink_layer.training as _st
from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.splink_layer._compat import linker_tf_column_names
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.storage.models import LabelSet, ReviewRound

from .model_registry import (
    _as_dict,
    _clamp_settings_probabilities,
    _cleanup_linker_cursor,
    _done,
    _finish_job,
    _is_cancelled_error,
    _model_blocking_hash,
    _resolve_ckpt_dir,
    _resolve_temp_dir,
    is_finite_num,
)

if TYPE_CHECKING:
    from pathlib import Path

    from sqlalchemy.orm import Session

    from fused_engine.schemas import JobContext
    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)


def _tr_pkg() -> Any:
    return sys.modules["fused_engine.training"]


def _comp_cols(comp: Any) -> list[str]:
    if not isinstance(comp, dict):
        with contextlib.suppress(Exception):
            comp = (
                comp.get_comparison("duckdb").as_dict()
                if callable(getattr(comp, "get_comparison", None))
                else comp.as_dict()
            )
    if not isinstance(comp, dict):
        c = (
            getattr(comp, "column_name", None)
            or getattr(comp, "col_name", None)
            or getattr(comp, "output_column_name", None)
        )
        return [str(c)] if c else []
    found: list[str] = []
    for lv in comp.get("comparison_levels", []):
        cd = lv.get("sql_condition") if isinstance(lv, dict) else getattr(lv, "sql_condition", None)
        if not cd or str(cd).strip().upper() == "ELSE":
            continue
        if (ast := bc.normalize_sql_ast(str(cd))) is not None and (
            ast_cols := [
                col.name for col in ast.find_all(exp.Column) if (col.table or "").lower() in ("l", "r") and col.name
            ]
        ):
            found.extend(ast_cols)
        elif m := re.search(r'"((?:[^"]|"")+)_l"|([a-zA-Z0-9_]+)_l\b', str(cd)):
            found.append(m.group(1).replace('""', '"') if m.group(1) else m.group(2))
    if dedup := list(dict.fromkeys(found)):
        return dedup
    c = comp.get("column_name") or comp.get("col_name") or comp.get("column") or comp.get("output_column_name")
    return [str(c)] if c else []


def _norm_rule_sql(raw: Any, avail: set[str] | None = None) -> str:
    s = bc.extract_rule_sql(raw).strip()
    if not s:
        return ""
    ast = bc.normalize_sql_ast(s, avail)
    return str(ast.sql("duckdb")) if ast is not None else s


def _ensure_em_comparison_coverage(
    rules_to_train: list[str], comparisons: list[Any], candidate_blocking_rules: list[str] | None = None
) -> list[str]:
    comp_col_sets = [cs for comp in comparisons if (cs := _comp_cols(comp))]
    if len(comp_col_sets) < 2 or not rules_to_train:
        return list(rules_to_train)
    out = list(rules_to_train)
    candidates = [r for r in (candidate_blocking_rules or []) if r]
    all_cols = list(dict.fromkeys(c for cs in comp_col_sets for c in cs))
    for cs in comp_col_sets:
        pats = [
            re.compile(rf'\b{re.escape(c)}\b|"{re.escape(c.replace(chr(34), chr(34) * 2))}"', re.IGNORECASE) for c in cs
        ]
        if not all(any(p.search(_norm_rule_sql(r)) for p in pats) for r in out):
            continue
        if (
            cand := next((r for r in candidates if not any(p.search(_norm_rule_sql(r)) for p in pats)), None)
        ) is not None:
            if cand not in out:
                out.append(cand)
        elif len(others := [c for c in all_cols if c.lower() not in {x.lower() for x in cs}]) >= 2:
            q0, q1 = others[0].replace('"', '""'), others[1].replace('"', '""')
            if (rule := f'l."{q0}" = r."{q0}" AND l."{q1}" = r."{q1}"') not in out:
                out.append(rule)
    return out


def _raise_holdout_retrain_forbidden() -> None:
    raise FuseProblemError(
        409,
        "Cannot retrain model using holdout evaluation dataset.",
        title="Holdout Retrain Forbidden",
        code="HOLDOUT_RETRAIN_FORBIDDEN",
        remediation="Select an active-learning ('human') label set for model training.",
    )


def _check_training_quarantine(session: Session, lsid: str | None, round_id: str | None) -> None:
    if lsid is not None:
        ls = session.get(LabelSet, lsid)
        if ls is None:
            raise ValueError(f"Label set '{lsid}' does not exist.")
        if ls.kind == "holdout":
            _raise_holdout_retrain_forbidden()
    if (
        round_id is not None
        and (rr := session.get(ReviewRound, round_id)) is not None
        and isinstance(rr.metrics_delta_json, dict)
        and rr.metrics_delta_json.get("kind") == "holdout_4band"
    ):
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
    return _validate_deterministic_rules(params.get("deterministic_matching_rules")) or _validate_deterministic_rules(
        cfg.get("deterministic_matching_rules")
    )


def validate_training_params(params: dict[str, Any], store: ProjectStore) -> None:
    if (mp := params.get("max_pairs")) is not None and (not is_finite_num(mp) or float(mp) <= 0.0):
        raise ValueError(f"max_pairs must be greater than 0, got {mp}")
    if (sp := params.get("record_sample_proportion")) is not None and (
        not is_finite_num(sp) or not (0.0 < float(sp) <= 1.0)
    ):
        raise ValueError(f"record_sample_proportion must be greater than 0 and at most 1.0, got {sp}")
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


def _init_env(
    ctx: JobContext, params: dict[str, Any], prefix: str, label: str
) -> tuple[Any, dict[str, Any], int, dict[str, str], Path, dict[str, Any]]:
    validate_training_params(params, ctx.store)
    ctx.check_cancelled()
    if _tr_pkg()._begin(ctx, "init", 10):
        _done(ctx, "init")
    con = ctx.get_duckdb_cursor()
    try:
        cfg = ctx.store.read_config()
        seed = su.resolve_project_seed(cfg, params.get("seed"))
        su.apply_deterministic_seed(con, seed)
        if not (input_tables := su.resolve_input_tables(con, cfg)):
            raise ValueError(f"Input tables are required for {label}.")
        ckpt_file, saved = _resolve_ckpt_dir(ctx.store) / f"{prefix}_{ctx.job_id}.json", dict[str, Any]()
        if ckpt_file.exists():
            try:
                raw_saved = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if isinstance(raw_saved, dict):
                    saved = cast("dict[str, Any]", raw_saved)
                else:
                    logger.warning(
                        "Ignoring non-object training checkpoint %s; unlinking for clean recompute", ckpt_file
                    )
                    ckpt_file.unlink(missing_ok=True)
            except Exception as exc:
                logger.warning("Corrupted training checkpoint %s (%s); unlinking for clean recompute", ckpt_file, exc)
                with contextlib.suppress(OSError):
                    ckpt_file.unlink(missing_ok=True)
        return con, cfg, seed, input_tables, ckpt_file, saved
    except Exception:
        with contextlib.suppress(Exception):
            con.close()
        raise


def _table_avail_cols(con: Any, tables: Sequence[str]) -> set[str] | None:
    avail: set[str] = set()
    for t in tables:
        with contextlib.suppress(Exception):
            avail |= {c.lower() for c in su.describe_cols(con, t) if c}
    return avail or None


def _resolve_rules(
    con: Any,
    input_tables: dict[str, str],
    params: dict[str, Any],
    cfg: dict[str, Any],
    kind: str,
    comparisons: list[Any],
) -> tuple[list[str], list[Any], int]:
    tr_override = _validate_training_rule(params.get("training_rule"))
    raw_tr: list[Any] = (
        [tr_override]
        if tr_override
        else list(params.get("training_rules") or cfg.get("training_rules") or cfg.get("blocking") or [])
    )
    tl = list(input_tables.values())
    avail = _table_avail_cols(con, tl)
    tr = [
        s for r in raw_tr if bc.is_rule_enabled(r) and not bc.extract_rule_arrays(r) and (s := _norm_rule_sql(r, avail))
    ]
    if not tr and kind not in ("u", "prior"):
        raise ValueError("rules_to_train is required for EM training.")
    br: list[Any] = [
        b
        for r in (params.get("blocking_rules_to_generate_predictions") or cfg.get("blocking") or raw_tr)
        for b in bc.expand_blocking_rule(r)
    ]
    br, tr = bc.filter_rules_for_tables(con, tl, br), bc.filter_rules_for_tables(con, tl, tr)
    if not tr and kind not in ("u", "prior"):
        raise ValueError("rules_to_train is required for EM training.")
    norm_cands = [_norm_rule_sql(b, avail) for b in br if isinstance(b, str)]
    return _ensure_em_comparison_coverage(tr, comparisons, [c for c in norm_cands if c]), br, len(tr)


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
    for method_name in (
        "m_u_values_interactive_history_chart",
        "match_weights_interactive_history_chart",
        "probability_two_random_records_match_iteration_chart",
    ):
        if (spec := _capture_chart_spec(sess, method_name)) is not None:
            entry[method_name] = spec
    return entry if len(entry) > 2 else None


def _build_session_charts_payload(linker: Any, session_entries: list[dict[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if session_entries:
        payload["sessions"] = session_entries
    if (vis := getattr(linker, "visualisations", None)) is not None and (
        pec := _capture_chart_spec(vis, "parameter_estimate_comparisons_chart")
    ) is not None:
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


def _run_em_sessions(
    ctx: JobContext, linker: Any, rules: list[str], init_cnt: int, total_rows: int, params: dict[str, Any]
) -> tuple[dict[str, Any], Any]:
    pkg = _tr_pkg()
    em_max: int | None = params.get("max_pairs") or (1_000_000 if total_rows > 500_000 else None)
    em_prop = _resolve_em_proportion(total_rows, params)
    fix_u = True if params.get("fix_u_probabilities") is None else bool(params["fix_u_probabilities"])
    est_no_tf = (
        True
        if params.get("estimate_without_term_frequencies") is None
        else bool(params["estimate_without_term_frequencies"])
    )
    ok, last_err, session_entries = 0, None, list[dict[str, Any]]()
    for idx, rule in enumerate(rules):
        ctx.check_cancelled()
        rule_max = _resolve_em_rule_max_pairs(linker, rule, em_max, em_prop)
        try:
            res = pkg.estimate_parameters_using_expectation_maximisation(
                linker,
                training_rule=rule,
                fix_u_probabilities=fix_u,
                estimate_without_term_frequencies=est_no_tf,
                max_pairs=rule_max,
                record_sample_proportion=em_prop,
            )
            sess, linker = res if isinstance(res, tuple) and len(res) == 2 else (res, linker)
            ok += 1
            if (entry := _capture_em_session_entry(sess, idx, rule)) is not None:
                session_entries.append(entry)
        except Exception as err:
            if _is_cancelled_error(err, ctx):
                raise
            last_err = err
            if idx == 0 and init_cnt == 1:
                raise ValueError(
                    f"EM training failed on rule '{rule}'. The dataset or sample size may be too small: {err}"
                ) from err
    if ok == 0 and last_err is not None:
        raise ValueError(
            f"All EM training sessions failed. Sample size or candidate pair counts too small: {last_err}"
        ) from last_err
    charts_payload = _build_session_charts_payload(linker, session_entries)
    linker = cast("Any", _st.clamp_linker_probabilities(linker)) or linker
    return charts_payload, linker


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
    raw_cols = [
        *linker_tf_column_names(linker),
        *_extract_settings_tf_columns(settings_dict),
        *(str(c) for c in (params.get("tf_adjustment_columns") or ())),
    ]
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


def _materialize_tf_tables(
    con: Any,
    store: ProjectStore,
    linker: Any,
    aligned_tables: Mapping[str, str],
    settings_dict: Mapping[str, Any],
    params: Mapping[str, Any],
) -> list[str]:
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
        _tr_pkg().materialize_tf_tables(
            con, linker, aligned_tables, cache_dir=cache_dir, columns=actual_cols, force=True
        )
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
        comp_col = str(
            cc.get("output_column_name") or cc.get("column_name") or cc.get("col_name") or cc.get("column") or ""
        ).strip()
        if comp_col.lower() in wanted:
            if isinstance(lvs := cc.get("comparison_levels"), list):
                new_lvs = [dict(lv) if isinstance(lv, Mapping) else lv for lv in lvs]
                for lv in new_lvs:
                    if (
                        isinstance(lv, dict)
                        and not lv.get("is_null_level")
                        and str(lv.get("sql_condition") or "").strip().upper() != "ELSE"
                    ):
                        lv["tf_adjustment"] = True
                        break
                cc["comparison_levels"] = new_lvs
            else:
                cc["term_frequency_adjustments"] = True
        out.append(cc)
    return out


def _run_prior_stage(
    ctx: JobContext,
    con: Any,
    aligned_tables: dict[str, str],
    cfg: dict[str, Any],
    params: dict[str, Any],
    kind: str,
    link_type: str,
    uid_col: str,
    seed: int,
    saved: dict[str, Any],
    ckpt_file: Path,
) -> Any:
    prior_prob = saved.get("prior_prob")
    det_rules = (
        _validate_deterministic_rules(params.get("deterministic_matching_rules"))
        if kind == "u"
        else _resolve_deterministic_rules(params, cfg)
    )
    if _tr_pkg()._begin(ctx, "prior", 30, saved, "prior_prob" if (det_rules or kind == "prior") else None):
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
    con: Any,
    cfg: dict[str, Any],
    input_tables: dict[str, str],
    aligned_tables: dict[str, str],
    temp_views: list[str],
    params: dict[str, Any],
    kind: str,
    link_type: str,
    uid_col: str,
    prior_prob: Any,
    saved: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str], list[str], list[Any], int]:
    raw_cmps = params.get("comparisons") or cfg.get("comparisons", [])
    if not raw_cmps:
        raise ValueError("Comparisons are required for training.")
    comparisons = _apply_tf_column_overrides(raw_cmps, params.get("tf_adjustment_columns"))
    rules_to_train, blocking_rules, init_cnt = _resolve_rules(con, aligned_tables, params, cfg, kind, comparisons)
    if "settings_dict" in saved:
        settings_dict = dict(saved["settings_dict"])
    else:
        settings_dict = {
            "link_type": link_type,
            "unique_id_column_name": uid_col,
            "blocking_rules_to_generate_predictions": blocking_rules,
            "comparisons": comparisons,
        }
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
        aligned_tables = _tr_pkg().prepare_widened_multisource_views(
            con, input_tables, temp_views, cfg=cfg, uid_col=str(settings_dict["unique_id_column_name"])
        )
    return settings_dict, aligned_tables, rules_to_train, blocking_rules, init_cnt


def _save_trained_model(
    ctx: JobContext,
    con: Any,
    store: ProjectStore,
    linker: Any,
    input_tables: dict[str, str],
    blocking_rules: list[Any],
    settings_dict: dict[str, Any],
    params: dict[str, Any],
    kind: str,
    seed: int,
    saved: dict[str, Any],
    ckpt_file: Path,
) -> None:
    pkg = _tr_pkg()
    if not pkg._begin(ctx, "save_model", 95, saved, "model_version"):
        return
    if not saved.get("model_version"):
        linker = cast("Any", _st.clamp_linker_probabilities(linker)) or linker
        cur_cfg = store.read_config() if hasattr(store, "read_config") else {}
        meta: dict[str, Any] = {
            "kind": kind,
            "seed": seed,
            "blocking_hash": _model_blocking_hash(
                con,
                input_tables,
                blocking_rules or settings_dict.get("blocking_rules_to_generate_predictions") or [],
                link_type=su.reconcile_link_type(settings_dict, cur_cfg, len(input_tables)),
                metablocking=cur_cfg.get("metablocking"),
            ),
            "label_set_id": params.get("label_set_id"),
            "description": f"Trained model ({kind}, seed={seed})",
            "metrics": {},
            "applied": bool(params.get("applied", True)),
        }
        if params.get("threshold_weight") is not None:
            meta["threshold_weight"] = float(params["threshold_weight"])
        mv = pkg.save_model_version(
            None,
            store,
            _clamp_settings_probabilities(_as_dict(linker)),
            meta,
            session_charts=saved.get("session_charts"),
        )
        saved["model_version"] = mv.version
    _done(ctx, "save_model", ckpt=(ckpt_file, saved))


def run_training_job(ctx: JobContext) -> None:
    pkg = _tr_pkg()
    store, params = ctx.store, dict(getattr(ctx, "params", {}) or {})
    con: Any = None
    linker: Any = None
    temp_views: list[str] = []
    try:
        con, cfg, seed, input_tables, ckpt_file, saved = _init_env(ctx, params, "train_ckpt", "training")
        kind, link_type = params.get("kind", "em"), su.resolve_link_type(cfg, len(input_tables))
        first_src, first_tbl = next(iter(input_tables.items()))
        uid_col = str(
            params.get("unique_id_column_name")
            or cfg.get("unique_id_column_name")
            or su.resolve_unique_id_col(con, first_tbl, cfg=cfg, source_name=first_src)
        )
        aligned_tables = pkg.prepare_widened_multisource_views(con, input_tables, temp_views, cfg=cfg, uid_col=uid_col)
        prior_prob = _run_prior_stage(
            ctx, con, aligned_tables, cfg, params, kind, link_type, uid_col, seed, saved, ckpt_file
        )
        settings_dict, aligned_tables, rules_to_train, blocking_rules, init_cnt = _prepare_training_linker_inputs(
            con, cfg, input_tables, aligned_tables, temp_views, params, kind, link_type, uid_col, prior_prob, saved
        )
        linker = create_splink_linker(
            con=con,
            input_tables=aligned_tables,
            settings=settings_dict,
            temp_dir=_resolve_temp_dir(store),
            validate_settings=False,
        )
        total_rows = sum(su.count_table_rows(con, t, store) for t in input_tables.values())
        if kind != "prior":
            pkg._materialize_tf_tables(con, store, linker, aligned_tables, settings_dict, params)
        if kind != "prior" and pkg._begin(ctx, "u_estimation", 60, saved, "settings_dict"):
            raw_u_mp = params.get("max_pairs") if kind == "u" else None
            mp, nc = (
                min(max(1, int(raw_u_mp or 5_000_000)), 50_000_000),
                int(params.get("num_chunks") or (10 if total_rows > 500_000 else 1)),
            )
            linker = pkg.estimate_u_using_random_sampling(linker, max_pairs=mp, seed=seed, num_chunks=nc) or linker
            saved["settings_dict"] = _as_dict(linker)
            _done(ctx, "u_estimation", ckpt=(ckpt_file, saved))
        if kind not in ("u", "prior") and pkg._begin(ctx, "em_training", 85, saved, "em_trained"):
            em_out = pkg._run_em_sessions(ctx, linker, rules_to_train, init_cnt, total_rows, params)
            session_charts, linker = em_out if isinstance(em_out, tuple) and len(em_out) == 2 else (em_out, linker)
            if session_charts:
                saved["session_charts"] = session_charts
            saved["settings_dict"] = _clamp_settings_probabilities(_as_dict(linker))
            saved["em_trained"] = True
            _done(ctx, "em_training", ckpt=(ckpt_file, saved))
        _save_trained_model(
            ctx, con, store, linker, input_tables, blocking_rules, settings_dict, params, kind, seed, saved, ckpt_file
        )
        _finish_job(ctx, store, applied=bool(params.get("applied", True)))
        ckpt_file.unlink(missing_ok=True)
    finally:
        _cleanup_linker_cursor(con, linker, temp_views=temp_views)
