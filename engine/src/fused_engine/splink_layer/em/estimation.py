"""Splink random-sampling u estimation, EM training, and Dirichlet-shrunk m estimation from labels."""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import duckdb
import splink.blocking_analysis as ba

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.em.blocking_analysis import SPLINK_BLOCKING_ANALYSIS_LOCK
from fused_engine.splink_layer.em.probabilities import (
    PROB_EPSILON,
    _is_finite_num,
    _is_fixed_m,
    _merge_sample_map,
    _project_bounded_simplex,
    _validate_fixed_levels,
    clamp_linker_probabilities,
    reconcile_em_session_medians,
)
from fused_engine.splink_layer.settings import _build_blocking_rule_creator
from fused_engine.sqlutil import drop_rel, escape_identifier, sql_str

if TYPE_CHECKING:
    from collections.abc import Sequence

    from splink import Linker

type _Rule = str | _c.BlockingRuleCreator
type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection

CLERICAL_MATCH_THRESHOLD: float = 0.5
ACTIVE_LEARNING_QUEUE_SOURCES: frozenset[str] = frozenset({"uncertain", "suspicious", "bridge", "active_learning"})


def probe_em_rule_pair_count(linker: Any, blocking_rule: _Rule, record_sample_proportion: float) -> float | None:
    """Estimate total blocked pairs for a single EM rule so explicit record_sample_proportion < 1.0 downsamples in Splink 5."""
    con = _c.get_linker_duckdb_con(linker)
    idfs = list((getattr(linker, "_input_tables_dict", None) or {}).values())
    if con is None or not idfs:
        return None
    lt = _c.linker_link_type(linker, default="dedupe_only") or "dedupe_only"
    uid_col, src_col = _c.linker_uid_and_src_cols(linker, default_src=None)
    built = _build_blocking_rule_creator(blocking_rule)
    brs = built if isinstance(built, list) else [built]
    before = _c.splink_table_names(linker)
    props = (float(record_sample_proportion), *(p for p in (0.25, 1.0) if p > float(record_sample_proportion)))
    try:
        for prop in props:
            with SPLINK_BLOCKING_ANALYSIS_LOCK:
                recs = ba.count_comparisons_from_blocking_rules(
                    idfs if len(idfs) > 1 else idfs[0],
                    blocking_rules=brs,
                    link_type=cast("Any", lt),
                    unique_id_column_name=uid_col,
                    source_dataset_column_name=src_col if len(idfs) > 1 else None,
                    record_sample_proportion=prop,
                )
            if not recs:
                return None
            last = recs[-1]
            est = float(last.get("cumulative_comparison_count") or 0.0)
            tot = float(last.get("total_possible_comparison_count") or 0.0)
            if est > 0.0 or tot <= 0.0:
                return min(est, tot) if tot > 0.0 else est
        return 0.0
    except Exception:
        return None
    finally:
        with contextlib.suppress(Exception):
            getattr(con, "_raw", con).unregister("result_df")
        drop_rel(con, "result_df")
        _c.drop_created_tables(con, linker, before)


def estimate_u_using_random_sampling(
    linker: Linker, max_pairs: int | float = 5_000_000, seed: int | None = 42, **kw: Any
) -> Linker:
    before, con = _c.splink_table_names(linker), _c.get_linker_duckdb_con(linker)
    try:
        linker.training.estimate_u_using_random_sampling(
            max_pairs=float(max(1, max_pairs)),
            seed=seed,
            min_count_per_level=int(kw.get("min_count_per_level", 10)),
            num_chunks=int(kw.get("num_chunks", 1)),
        )
        return clamp_linker_probabilities(linker)
    finally:
        if con is not None:
            _c.drop_created_tables(con, linker, before)


def _prepare_em_linker_and_kwargs(linker: Linker, kw: Mapping[str, Any]) -> tuple[Linker, _Rec]:
    upd: dict[str, Any] = {}
    if kw.get("max_iterations") is not None:
        upd["max_iterations"] = int(kw["max_iterations"])
    if kw.get("tolerance") is not None:
        upd["em_convergence"] = float(kw["tolerance"])
    work_linker = cast("Linker", _c.clone_linker_with_settings(linker, **upd)) if upd else linker
    default_no_tf = not bool(_c.linker_tf_column_names(work_linker))
    raw_no_tf = kw.get("estimate_without_term_frequencies")
    ek: _Rec = {
        "fix_u_probabilities": bool(kw.get("fix_u_probabilities", True)),
        "fix_m_probabilities": bool(kw.get("fix_m_probabilities", False)),
        "max_pairs": float(kw["max_pairs"]) if kw.get("max_pairs") is not None else None,
        "record_sample_proportion": float(kw.get("record_sample_proportion", 1.0)),
        "fix_probability_two_random_records_match": bool(kw.get("fix_probability_two_random_records_match", False)),
        "estimate_without_term_frequencies": default_no_tf if raw_no_tf is None else bool(raw_no_tf),
    }
    return work_linker, ek


def _run_em_branch(linker: Linker, norm_rule: Any, ek: _Rec) -> Any:
    rule_arg = getattr(norm_rule, "sql_condition", None) or getattr(norm_rule, "rule_sql", None) or norm_rule
    try:
        return linker.training.estimate_parameters_using_expectation_maximisation(norm_rule, **ek)
    except _c.EMTrainingException as e:
        raise ValueError(f"EM training failed on rule '{rule_arg}': {e}") from e
    except _c.SplinkException as e:
        if "__splink__agreement_pattern_counts" in str(e) and "count(*) as agreement_pattern_count" in str(e):
            return None
        raise ValueError(f"Splink training exception: {e}") from e


def _collect_prior_em_samples(
    linker: Linker, work_linker: Linker, ek: _Rec
) -> tuple[dict[tuple[str, int, str], list[float]], dict[tuple[str, int, str], list[float]]]:
    carried = _c.get_carried_em_samples(linker)
    native = _c.trained_prob_snapshots(linker, PROB_EPSILON)[0] if work_linker is not linker else {}
    all_prior = _merge_sample_map(carried, native)
    active = {t for t, fixed in (("m", ek["fix_m_probabilities"]), ("u", ek["fix_u_probabilities"])) if not fixed}
    prior = {k: vs for k, vs in all_prior.items() if k[2] in active}
    inactive = {k: vs for k, vs in all_prior.items() if k[2] not in active}
    _c.set_carried_em_samples(work_linker, inactive)
    return prior, carried


def estimate_parameters_using_expectation_maximisation(
    linker: Linker, blocking_rule: _Rule | None = None, **kw: Any
) -> tuple[Any, Linker]:
    if (rule := blocking_rule if blocking_rule is not None else kw.get("training_rule")) is None:
        raise ValueError("A blocking_rule or training_rule must be provided for EM estimation.")
    built = _build_blocking_rule_creator(rule)
    raw_brs = built if isinstance(built, list) else [built]
    branches = [b for b in raw_brs if not getattr(b, "arrays_to_explode", None)] or raw_brs
    work_linker, ek = _prepare_em_linker_and_kwargs(linker, kw)
    prior_samples, orig_carried = _collect_prior_em_samples(linker, work_linker, ek)
    before, con, sess = _c.splink_table_names(work_linker), _c.get_linker_duckdb_con(work_linker), None
    try:
        for norm_rule in branches:
            if (branch_sess := _run_em_branch(work_linker, norm_rule, ek)) is not None:
                sess = branch_sess
        if prior_samples:
            work_linker = reconcile_em_session_medians(work_linker, prior_samples)
        return sess, work_linker
    except BaseException:
        if work_linker is linker:
            _c.set_carried_em_samples(linker, orig_carried)
        raise
    finally:
        if con is not None:
            _c.drop_created_tables(con, work_linker, before)


def _chk_lbls(linker: Linker, tbl: str | None) -> tuple[_Con, str, str, set[str], str, int, bool]:
    if not tbl:
        raise ValueError("labels_table_name must be provided.")
    if (con := _c.get_linker_duckdb_con(linker)) is None:
        raise ValueError("Linker db_api does not have an active DuckDB connection.")
    te = escape_identifier(tbl)
    try:
        cnt = int((con.execute(f"SELECT count(*) FROM {te}").fetchone() or (0,))[0])  # noqa: S608
    except Exception as e:
        raise ValueError(f"Failed to query labels table '{tbl}': {e}") from e
    if cnt == 0:
        raise ValueError(f"Labels table '{tbl}' contains 0 records.")
    ci = con.execute(f"DESCRIBE {te}").fetchall()
    cnames = {str(r[0]).lower() for r in ci}
    uid_col, raw_src_col = _c.linker_uid_and_src_cols(linker, default_src="source_dataset")
    src_col = raw_src_col or "source_dataset"
    alias_map: dict[str, str] = {}
    if (
        uid_col.lower() != "unique_id"
        and f"{uid_col.lower()}_l" not in cnames
        and f"{uid_col.lower()}_r" not in cnames
        and "unique_id_l" in cnames
        and "unique_id_r" in cnames
    ):
        alias_map.update(unique_id_l=f"{uid_col}_l", unique_id_r=f"{uid_col}_r")
    if (
        src_col.lower() != "source_dataset"
        and f"{src_col.lower()}_l" not in cnames
        and f"{src_col.lower()}_r" not in cnames
        and "source_dataset_l" in cnames
        and "source_dataset_r" in cnames
    ):
        alias_map.update(source_dataset_l=f"{src_col}_l", source_dataset_r=f"{src_col}_r")
    need_alias = bool(alias_map)
    ecols = ", ".join(
        f"{escape_identifier(cn)} AS {escape_identifier(alias_map[cn.lower()])}"
        if cn.lower() in alias_map
        else escape_identifier(cn)
        for r in ci
        if (cn := str(r[0]))
    )
    return con, tbl, te, cnames, ecols, cnt, need_alias


def _read_mu_nonnull_counts(
    con: _Con, linker: Linker, before: set[str]
) -> tuple[bool, dict[tuple[str, int], float], dict[str, float]]:
    mu_tbls = sorted(t for t in (_c.splink_table_names(linker) - before) if t.startswith("__splink__m_u_counts_"))
    level_counts: dict[tuple[str, int], float] = {}
    comp_counts: dict[str, float] = {}
    for mt in mu_tbls:
        q = (
            f"SELECT output_column_name, CAST(comparison_vector_value AS INTEGER), COALESCE(SUM(m_count), 0.0) "  # noqa: S608
            f"FROM {escape_identifier(mt)} "
            f"WHERE comparison_vector_value >= 0 AND output_column_name != '_probability_two_random_records_match' "
            f"GROUP BY output_column_name, comparison_vector_value"
        )
        with contextlib.suppress(Exception):
            for cname, cvv, nval in con.execute(q).fetchall():
                cn = str(cname)
                val = float(nval or 0.0)
                key = (cn, int(cvv))
                level_counts[key] = level_counts.get(key, 0.0) + val
                comp_counts[cn] = comp_counts.get(cn, 0.0) + val
    return bool(mu_tbls), level_counts, comp_counts


def _comp_cv_case_sql(comp_d: Mapping[str, Any], cv_vals: Sequence[int]) -> str | None:
    raw_levels = comp_d.get("comparison_levels")
    if not isinstance(raw_levels, list):
        return None
    branches: list[str] = []
    else_cv = 0
    nn_idx = 0
    for lv in raw_levels:
        if not isinstance(lv, Mapping):
            continue
        cond = str(lv.get("sql_condition") or "").strip()
        if lv.get("is_null_level"):
            if cond and cond.upper() != "ELSE":
                branches.append(f"WHEN ({cond}) THEN -1")
            continue
        cv = cv_vals[nn_idx] if nn_idx < len(cv_vals) else 0
        nn_idx += 1
        if cond.upper() == "ELSE":
            else_cv = cv
        elif cond:
            branches.append(f"WHEN ({cond}) THEN {int(cv)}")
    return f"CASE {' '.join(branches)} ELSE {int(else_cv)} END" if branches else None


def _fallback_nonnull_counts_from_labels(
    con: _Con, linker: Linker, tgt: str, comp_dicts: Sequence[Mapping[str, Any]], cv_lists: Sequence[Sequence[int]]
) -> tuple[bool, dict[tuple[str, int], float], dict[str, float]]:
    """Compute exact per-level non-null counts directly from blocked positive labels when __splink__m_u_counts_* is absent."""
    sdf: Any = None
    try:
        pipe = _c.CTEPipeline()
        _c.enqueue_df_concat_with_tf(linker, pipe)
        pipe.enqueue_list_of_sqls(_c.block_from_labels(linker, tgt, include_clerical_match_score=False))
        sdf = cast("Any", linker)._db_api.sql_pipeline_to_splink_dataframe(pipe)
        bname = escape_identifier(sdf.physical_name)
        level_counts: dict[tuple[str, int], float] = {}
        comp_counts: dict[str, float] = {}
        for cd, cvs in zip(comp_dicts, cv_lists, strict=True):
            cname = str(cd.get("output_column_name") or "")
            if not cname or (case_sql := _comp_cv_case_sql(cd, cvs)) is None:
                continue
            q = f"SELECT cv, COUNT(*) FROM (SELECT {case_sql} AS cv FROM {bname}) WHERE cv >= 0 GROUP BY cv"  # noqa: S608
            for cvv, nval in con.execute(q).fetchall():
                val = float(nval or 0.0)
                level_counts[(cname, int(cvv))] = val
                comp_counts[cname] = comp_counts.get(cname, 0.0) + val
        return True, level_counts, comp_counts
    except Exception:
        return False, {}, {}
    finally:
        _c.drop_sdfs(sdf, force=True)


def _prepare_positive_labels_target(
    con: _Con,
    tbl: str,
    te: str,
    cnames: set[str],
    ecols: str,
    pos_cnt: int,
    need_alias: bool,
    exclude_queue_sources: Sequence[str] | frozenset[str] = ACTIVE_LEARNING_QUEUE_SOURCES,
) -> tuple[str, str | None, int]:
    has_score = "clerical_match_score" in cnames
    has_qs = "queue_source" in cnames and bool(exclude_queue_sources)
    if not has_score and not has_qs and not need_alias:
        return tbl, None, pos_cnt
    pos_pred = (
        f"isfinite(TRY_CAST(clerical_match_score AS DOUBLE)) "
        f"AND TRY_CAST(clerical_match_score AS DOUBLE) >= {CLERICAL_MATCH_THRESHOLD} "
        f"AND TRY_CAST(clerical_match_score AS DOUBLE) <= 1.0"
        if has_score
        else ""
    )
    if has_score:
        tot_pos = int((con.execute(f"SELECT count(*) FROM {te} WHERE {pos_pred}").fetchone() or (0,))[0])  # noqa: S608
        if tot_pos == 0:
            raise ValueError(f"Labels table '{tbl}' has 0 clerical_match_score >= {CLERICAL_MATCH_THRESHOLD} rows.")
    preds = [p for p in (pos_pred,) if p]
    if has_qs:
        excl = ", ".join(sql_str(str(s).strip().lower()) for s in sorted(set(exclude_queue_sources)))
        preds.append(f"(queue_source IS NULL OR LOWER(TRIM(CAST(queue_source AS VARCHAR))) NOT IN ({excl}))")
    where_sql = f" WHERE {' AND '.join(preds)}" if preds else ""
    pos_tbl = f"_fuse_pos_labels_{uuid.uuid4().hex[:8]}"
    pe = escape_identifier(pos_tbl)
    con.execute(f"CREATE OR REPLACE TEMP TABLE {pe} AS SELECT {ecols} FROM {te}{where_sql}")  # noqa: S608
    if has_score or has_qs:
        pos_cnt = int((con.execute(f"SELECT count(*) FROM {pe}").fetchone() or (0,))[0])  # noqa: S608
    return pos_tbl, pos_tbl, pos_cnt


def _validate_alpha_0(raw: Any) -> float:
    if not _is_finite_num(raw) or float(raw) < 0.0:
        raise ValueError(f"alpha_0 must be a finite non-negative number, got {raw!r}")
    return float(raw)


def _shrink_level_m(c_k: float, n_c: float, reg: float, alpha_0: float) -> float:
    if n_c <= 0.0:
        return reg
    if alpha_0 <= 0.0:
        return c_k / n_c
    return (c_k + alpha_0 * reg) / (n_c + alpha_0)


def _shrink_comparison_m_dict(
    comp_d: Mapping[str, Any],
    cv_vals: Sequence[int],
    pr: Sequence[float | None],
    *,
    has_mu: bool,
    level_counts: Mapping[tuple[str, int], float],
    comp_counts: Mapping[str, float],
    pos_cnt: int,
    alpha_0: float,
) -> dict[str, Any]:
    alpha_val = _validate_alpha_0(alpha_0)
    cd = dict(comp_d)
    raw_levels = cd.get("comparison_levels")
    if not isinstance(raw_levels, list):
        return cd
    levels = [dict(lv) if isinstance(lv, Mapping) else lv for lv in raw_levels]
    nn = [lv for lv in levels if isinstance(lv, dict) and not lv.get("is_null_level")]
    cname = str(cd.get("output_column_name") or "")
    n_c = comp_counts.get(cname, 0.0) if (has_mu or cname in comp_counts) else float(pos_cnt)
    _, unfixed_lvs, sum_fixed = _validate_fixed_levels(nn, cname)
    if not unfixed_lvs:
        cd["comparison_levels"] = levels
        return cd
    unfixed = [(lv, cv, pv) for lv, cv, pv in zip(nn, cv_vals, pr, strict=True) if not _is_fixed_m(lv)]
    residual_mass = max(len(unfixed) * PROB_EPSILON, 1.0 - sum_fixed)
    raw_regs = [
        float(pv) if pv is not None and _is_finite_num(pv) and pv > 0.0 else (1.0 / len(unfixed))
        for _, _, pv in unfixed
    ]
    reg_sum = sum(raw_regs)
    norm_regs = [r / reg_sum for r in raw_regs] if reg_sum > 0.0 else [1.0 / len(unfixed)] * len(unfixed)
    counts = (
        [0.0] * len(unfixed)
        if n_c <= 0.0
        else [
            level_counts.get((cname, cv), 0.0) if has_mu else n_c * float(_c.safe_level_probabilities(lv)[0] or 0.0)
            for lv, cv, _ in unfixed
        ]
    )
    n_unfixed = sum(counts)
    alpha_eff = alpha_val * residual_mass
    raw_post = [_shrink_level_m(c_k, n_unfixed, nreg, alpha_eff) for c_k, nreg in zip(counts, norm_regs, strict=True)]
    for (lv, _, _), prob in zip(unfixed, _project_bounded_simplex(raw_post, residual_mass), strict=True):
        lv["m_probability"] = prob
    cd["comparison_levels"] = levels
    return cd


def estimate_m_from_pairwise_labels(linker: Linker, labels_table_name: str | None = None, **kw: Any) -> Linker:
    alpha_0 = _validate_alpha_0(kw.get("alpha_0", 20.0))
    excl_qs = kw.get("exclude_queue_sources", ACTIVE_LEARNING_QUEUE_SOURCES)
    con, tbl, te, cnames, ecols, pos_cnt, need_alias = _chk_lbls(linker, labels_table_name or kw.get("labels_table"))
    before = _c.splink_table_names(linker)
    pos_tbl: str | None = None
    comps = list(getattr(_c.get_settings_obj(linker), "comparisons", None) or ())
    try:
        tgt, pos_tbl, pos_cnt = _prepare_positive_labels_target(
            con, tbl, te, cnames, ecols, pos_cnt, need_alias, exclude_queue_sources=excl_qs or ()
        )
        if pos_cnt <= 0:
            return clamp_linker_probabilities(linker)
        nn_list = [
            [lv for lv in getattr(c, "comparison_levels", ()) if not getattr(lv, "is_null_level", False)] for c in comps
        ]
        priors = [[_c.safe_level_probabilities(lv, raw=False)[0] for lv in nn] for nn in nn_list]
        cv_lists = [[int(getattr(lv, "comparison_vector_value", -1)) for lv in nn] for nn in nn_list]
        for comp, nn in zip(comps, nn_list, strict=True):
            _validate_fixed_levels(nn, str(getattr(comp, "output_column_name", None) or ""))
        cast("Any", linker.training).estimate_m_from_pairwise_labels(tgt)
        has_mu, level_counts, comp_counts = _read_mu_nonnull_counts(con, linker, before)
        if isinstance(comp_dicts := _c.linker_settings_dict(linker).get("comparisons"), list):
            if not has_mu:
                has_mu, level_counts, comp_counts = _fallback_nonnull_counts_from_labels(
                    con, linker, tgt, comp_dicts, cv_lists
                )
            patched = [
                _shrink_comparison_m_dict(
                    cd,
                    cvs,
                    pr,
                    has_mu=has_mu,
                    level_counts=level_counts,
                    comp_counts=comp_counts,
                    pos_cnt=pos_cnt,
                    alpha_0=alpha_0,
                )
                for cd, cvs, pr in zip(comp_dicts, cv_lists, priors, strict=True)
            ]
            linker = cast("Linker", _c.clone_linker_with_settings(linker, comparisons=patched))
        return clamp_linker_probabilities(linker)
    finally:
        drop_rel(con, pos_tbl)
        _c.drop_created_tables(con, linker, before)


def _score_label_fold(fold_linker: Linker, val_tbl: str) -> _c.SplinkDataFrame:
    eff = _c.clone_linker_with_settings(
        fold_linker, retain_matching_columns=True, retain_intermediate_calculation_columns=False
    )
    with SPLINK_BLOCKING_ANALYSIS_LOCK:
        pipe = _c.CTEPipeline()
        _c.enqueue_df_concat_with_tf(eff, pipe)
        if _c.linker_has_comparisons(eff):
            pipe.enqueue_list_of_sqls(_c.predictions_from_sample_of_pairwise_labels_sql(eff, val_tbl))
        else:
            mw, mp = _c.linker_prior_mw_mp(eff)
            pipe.enqueue_list_of_sqls(_c.block_from_labels(eff, val_tbl, include_clerical_match_score=True))
            br_col = _c.select_found_by_blocking_rules(_c.get_settings_obj(eff))
            base_cols = ", ".join(escape_identifier(c) for c in _c.blocked_label_projection_cols(eff))
            pipe.enqueue_sql(
                f"SELECT CAST({mw} AS DOUBLE) AS match_weight, CAST({mp} AS DOUBLE) AS match_probability, {base_cols}, {br_col} FROM __splink__df_blocked",  # noqa: S608
                "__splink__labels_with_predictions",
            )
        return cast("_c.SplinkDataFrame", cast("Any", eff)._db_api.sql_pipeline_to_splink_dataframe(pipe))


def _oof_partition_labels(
    con: _Con, te: str, ecols: str, uid_col: str, src_col: str, cnames: set[str], n_folds: int
) -> tuple[str, int]:
    tok = uuid.uuid4().hex[:8]
    part_tbl = f"_fuse_oof_part_{tok}"
    pe = escape_identifier(part_tbl)
    q_ul, q_ur = escape_identifier(f"{uid_col}_l"), escape_identifier(f"{uid_col}_r")
    has_src = f"{src_col.lower()}_l" in cnames or "source_dataset_l" in cnames
    sl_e = f"CAST({escape_identifier(f'{src_col}_l')} AS VARCHAR)" if has_src else "'default'"
    sr_e = f"CAST({escape_identifier(f'{src_col}_r')} AS VARCHAR)" if has_src else "'default'"
    ord_h = f"hash({sl_e}, CAST({q_ul} AS VARCHAR), {sr_e}, CAST({q_ur} AS VARCHAR))"
    cls_e = f"CASE WHEN TRY_CAST(clerical_match_score AS DOUBLE) >= {CLERICAL_MATCH_THRESHOLD} THEN 1 ELSE 0 END"
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {pe} AS "  # noqa: S608
        f"SELECT {ecols}, ((ROW_NUMBER() OVER (PARTITION BY {cls_e} ORDER BY {ord_h}) - 1) % {n_folds})::INTEGER AS __fuse_fold "
        f"FROM {te} WHERE isfinite(TRY_CAST(clerical_match_score AS DOUBLE)) "
        f"AND TRY_CAST(clerical_match_score AS DOUBLE) >= 0.0 AND TRY_CAST(clerical_match_score AS DOUBLE) <= 1.0"
    )
    k_cnt = int((con.execute(f"SELECT COUNT(DISTINCT __fuse_fold) FROM {pe}").fetchone() or (0,))[0])  # noqa: S608
    return part_tbl, k_cnt


def _run_oof_fold(
    con: _Con,
    prior_linker: Linker,
    part_tbl: str,
    cols_keep: str,
    fold: int,
    oof_tbl: str,
    created: bool,
    alpha_0: float,
    exclude_queue_sources: Sequence[str] | frozenset[str],
) -> bool:
    tr_t, va_t = f"_fuse_oof_tr_{fold}_{uuid.uuid4().hex[:6]}", f"_fuse_oof_va_{fold}_{uuid.uuid4().hex[:6]}"
    sdf: Any = None
    try:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {escape_identifier(tr_t)} AS SELECT {cols_keep} FROM {escape_identifier(part_tbl)} WHERE __fuse_fold != {fold}"  # noqa: S608
        )
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {escape_identifier(va_t)} AS SELECT {cols_keep} FROM {escape_identifier(part_tbl)} WHERE __fuse_fold = {fold}"  # noqa: S608
        )
        cur_rm = bool(_c.linker_settings_dict(prior_linker).get("retain_matching_columns", False))
        base_lnk = cast("Linker", _c.clone_linker_with_settings(prior_linker, retain_matching_columns=not cur_rm))
        has_tr_pos = (
            int(
                (
                    con.execute(
                        f"SELECT COUNT(*) FROM {escape_identifier(tr_t)} WHERE isfinite(TRY_CAST(clerical_match_score AS DOUBLE)) AND TRY_CAST(clerical_match_score AS DOUBLE) >= {CLERICAL_MATCH_THRESHOLD} AND TRY_CAST(clerical_match_score AS DOUBLE) <= 1.0"  # noqa: S608
                    ).fetchone()
                    or (0,)
                )[0]
            )
            > 0
        )
        fold_lnk = (
            estimate_m_from_pairwise_labels(
                base_lnk, tr_t, alpha_0=alpha_0, exclude_queue_sources=exclude_queue_sources
            )
            if has_tr_pos
            else base_lnk
        )
        sdf = _score_label_fold(fold_lnk, va_t)
        sel_sql = f"SELECT clerical_match_score, match_weight, found_by_blocking_rules FROM {escape_identifier(sdf.physical_name)}"  # noqa: S608
        if not created:
            con.execute(f"CREATE OR REPLACE TEMP TABLE {escape_identifier(oof_tbl)} AS {sel_sql}")
            return True
        con.execute(f"INSERT INTO {escape_identifier(oof_tbl)} {sel_sql}")
        return True
    finally:
        _c.drop_sdfs(sdf, force=True)
        drop_rel(con, tr_t)
        drop_rel(con, va_t)


def build_oof_scored_labels_table(
    prior_linker: Linker,
    labels_table_name: str,
    *,
    alpha_0: float = 20.0,
    n_folds: int = 5,
    exclude_queue_sources: Sequence[str] | frozenset[str] = ACTIVE_LEARNING_QUEUE_SOURCES,
) -> tuple[_Con, str] | None:
    """Build a temporary DuckDB table of out-of-fold scored labels for leakage-free threshold calibration."""
    con, _tbl, te, cnames, ecols, _cnt, _need_alias = _chk_lbls(prior_linker, labels_table_name)
    if "clerical_match_score" not in cnames:
        return None
    uid_col, raw_src = _c.linker_uid_and_src_cols(prior_linker, default_src="source_dataset")
    src_col = raw_src or "source_dataset"
    part_tbl, k_actual = _oof_partition_labels(con, te, ecols, uid_col, src_col, cnames, max(2, int(n_folds)))
    if k_actual < 2:
        drop_rel(con, part_tbl)
        return None
    oof_tbl = f"_fuse_oof_scored_{uuid.uuid4().hex[:8]}"
    created = False
    try:
        cols_keep = ", ".join(escape_identifier(c) for c in con.table(part_tbl).columns if c != "__fuse_fold")
        for fold in range(k_actual):
            created = _run_oof_fold(
                con, prior_linker, part_tbl, cols_keep, fold, oof_tbl, created, alpha_0, exclude_queue_sources
            )
        return (con, oof_tbl) if created else None
    except Exception:
        drop_rel(con, oof_tbl)
        return None
    finally:
        drop_rel(con, part_tbl)
