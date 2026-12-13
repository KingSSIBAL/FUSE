"""Unsupervised EM training, random-sampling u estimation, prior estimation, and job runner."""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import fused_engine.splink_layer.training as _st
from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.splink_layer._compat import linker_tf_column_names
from fused_engine.splink_layer.em import check_bayes_factor_monotonicity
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
    _tr_pkg,
    is_finite_num,
)
from .tf_and_rules import _apply_tf_column_overrides as _apply_tf_column_overrides
from .tf_and_rules import _collect_tf_columns as _collect_tf_columns
from .tf_and_rules import _comp_cols as _comp_cols
from .tf_and_rules import _ensure_em_comparison_coverage as _ensure_em_comparison_coverage
from .tf_and_rules import _extract_settings_tf_columns as _extract_settings_tf_columns
from .tf_and_rules import _materialize_tf_tables as _materialize_tf_tables
from .tf_and_rules import _resolve_deterministic_rules, _validate_deterministic_rules, _validate_training_rule
from .tf_and_rules import _resolve_rules as _resolve_rules

if TYPE_CHECKING:
    from pathlib import Path

    from sqlalchemy.orm import Session

    from fused_engine.schemas import JobContext
    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)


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


def _pec_values(linker: Any) -> list[dict[str, Any]]:
    if (vis := getattr(linker, "visualisations", None)) is None or (
        pec := _capture_chart_spec(vis, "parameter_estimate_comparisons_chart")
    ) is None:
        return []
    vals = (pec.get("data") or {}).get("values")
    return [dict(v) for v in vals if isinstance(v, Mapping)] if isinstance(vals, list) else []


def _pec_key(v: Mapping[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
    return (
        v.get("comparison_name"),
        v.get("comparison_level_label"),
        v.get("comparison_vector_value"),
        v.get("estimate_description"),
        v.get("m_or_u"),
    )


def _merge_prior_pec(pec: dict[str, Any], prior_pec_values: list[dict[str, Any]] | None) -> None:
    if not prior_pec_values or not isinstance(data := pec.get("data"), dict):
        return
    raw_vals = data.get("values")
    cur_vals: list[Any] = raw_vals if isinstance(raw_vals, list) else []
    seen = {_pec_key(v) for v in cur_vals if isinstance(v, Mapping)}
    extra: list[dict[str, Any]] = []
    for v in prior_pec_values:
        k = _pec_key(v)
        if k not in seen:
            seen.add(k)
            extra.append(v)
    if extra:
        data["values"] = [*extra, *cur_vals]


def _build_session_charts_payload(
    linker: Any, session_entries: list[dict[str, Any]], prior_pec_values: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if session_entries:
        payload["sessions"] = session_entries
    if (vis := getattr(linker, "visualisations", None)) is not None and (
        pec := _capture_chart_spec(vis, "parameter_estimate_comparisons_chart")
    ) is not None:
        _merge_prior_pec(pec, prior_pec_values)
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
    if p_hat is not None and p_hat == 0.0:
        p_hat = _st.probe_em_rule_pair_count(linker, rule, 1.0)
    if p_hat is None or p_hat <= 0.0:
        return None
    return max(1, round(p_hat * (em_prop**2)))


def _prepare_next_em_linker(
    linker: Any, idx: int, prior_pec: list[dict[str, Any]], prior_samples: dict[tuple[str, int, str], list[float]]
) -> Any:
    if not idx:
        return linker
    st_lnk, sess_samples, did_clone = _st.stabilize_em_subfloor(linker)
    if not did_clone:
        return linker
    for k, vs in sess_samples.items():
        prior_samples.setdefault(k, []).extend(vs)
    if snap := _pec_values(linker):
        prior_pec.extend(snap)
    return st_lnk


def _run_em_sessions(
    ctx: JobContext, linker: Any, rules: list[str], init_cnt: int, total_rows: int, params: dict[str, Any]
) -> tuple[dict[str, Any], Any]:
    pkg = _tr_pkg()
    em_max: int | None = params.get("max_pairs") or (1_000_000 if total_rows > 500_000 else None)
    em_prop = _resolve_em_proportion(total_rows, params)
    fix_u = True if params.get("fix_u_probabilities") is None else bool(params["fix_u_probabilities"])
    est_no_tf = (
        not bool(linker_tf_column_names(linker))
        if params.get("estimate_without_term_frequencies") is None
        else bool(params["estimate_without_term_frequencies"])
    )
    ok, last_err, session_entries, prior_pec = 0, None, list[dict[str, Any]](), list[dict[str, Any]]()
    prior_samples: dict[tuple[str, int, str], list[float]] = {}
    for idx, rule in enumerate(rules):
        ctx.check_cancelled()
        linker = _prepare_next_em_linker(linker, idx, prior_pec, prior_samples)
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
    charts_payload = _build_session_charts_payload(linker, session_entries, prior_pec)
    if prior_samples:
        linker = _st.reconcile_em_session_medians(linker, prior_samples)
    linker = cast("Any", _st.clamp_linker_probabilities(linker)) or linker
    return charts_payload, linker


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
        clamped_settings = _clamp_settings_probabilities(_as_dict(linker))
        bf_diag = check_bayes_factor_monotonicity(clamped_settings)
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
            "metrics": {"bayes_factor_monotonicity": bf_diag},
            "applied": bool(params.get("applied", True)),
        }
        if params.get("threshold_weight") is not None:
            meta["threshold_weight"] = float(params["threshold_weight"])
        mv = pkg.save_model_version(None, store, clamped_settings, meta, session_charts=saved.get("session_charts"))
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
