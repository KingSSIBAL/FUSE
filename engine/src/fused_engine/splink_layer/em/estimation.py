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
    _project_bounded_simplex,
    _validate_fixed_levels,
    clamp_linker_probabilities,
)
from fused_engine.splink_layer.settings import _build_blocking_rule_creator
from fused_engine.sqlutil import drop_rel, escape_identifier

if TYPE_CHECKING:
    from collections.abc import Sequence

    from splink import Linker

type _Rule = str | _c.BlockingRuleCreator
type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection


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
    try:
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            recs = ba.count_comparisons_from_blocking_rules(
                idfs if len(idfs) > 1 else idfs[0],
                blocking_rules=brs,
                link_type=cast("Any", lt),
                unique_id_column_name=uid_col,
                source_dataset_column_name=src_col if len(idfs) > 1 else None,
                record_sample_proportion=float(record_sample_proportion),
            )
        if not recs:
            return None
        last = recs[-1]
        est = float(last.get("cumulative_comparison_count") or 0.0)
        tot = float(last.get("total_possible_comparison_count") or 0.0)
        return min(est, tot) if tot > 0.0 else est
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
    ek: _Rec = {
        "fix_u_probabilities": bool(kw.get("fix_u_probabilities", True)),
        "fix_m_probabilities": bool(kw.get("fix_m_probabilities", False)),
        "max_pairs": float(kw["max_pairs"]) if kw.get("max_pairs") is not None else None,
        "record_sample_proportion": float(kw.get("record_sample_proportion", 1.0)),
        "fix_probability_two_random_records_match": bool(kw.get("fix_probability_two_random_records_match", False)),
        "estimate_without_term_frequencies": bool(kw.get("estimate_without_term_frequencies", True)),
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


def estimate_parameters_using_expectation_maximisation(
    linker: Linker, blocking_rule: _Rule | None = None, **kw: Any
) -> tuple[Any, Linker]:
    if (rule := blocking_rule if blocking_rule is not None else kw.get("training_rule")) is None:
        raise ValueError("A blocking_rule or training_rule must be provided for EM estimation.")
    built = _build_blocking_rule_creator(rule)
    raw_brs = built if isinstance(built, list) else [built]
    branches = [b for b in raw_brs if not getattr(b, "arrays_to_explode", None)] or raw_brs
    work_linker, ek = _prepare_em_linker_and_kwargs(linker, kw)
    before, con, sess = _c.splink_table_names(linker), _c.get_linker_duckdb_con(linker), None
    try:
        for norm_rule in branches:
            if (branch_sess := _run_em_branch(work_linker, norm_rule, ek)) is not None:
                sess = branch_sess
        return sess, work_linker
    finally:
        if con is not None:
            _c.drop_created_tables(con, linker, before)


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


def _prepare_positive_labels_target(
    con: _Con, tbl: str, te: str, cnames: set[str], ecols: str, pos_cnt: int, need_alias: bool
) -> tuple[str, str | None, int]:
    if "clerical_match_score" not in cnames and not need_alias:
        return tbl, None, pos_cnt
    pos_tbl = f"_fuse_pos_labels_{uuid.uuid4().hex[:8]}"
    pe = escape_identifier(pos_tbl)
    where_sql = " WHERE TRY_CAST(clerical_match_score AS DOUBLE) = 1.0" if "clerical_match_score" in cnames else ""
    con.execute(f"CREATE OR REPLACE TEMP TABLE {pe} AS SELECT {ecols} FROM {te}{where_sql}")  # noqa: S608
    if "clerical_match_score" in cnames:
        pos_cnt = int((con.execute(f"SELECT count(*) FROM {pe}").fetchone() or (0,))[0])  # noqa: S608
        if pos_cnt == 0:
            raise ValueError(f"Labels table '{tbl}' has 0 clerical_match_score = 1.0 rows.")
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
    n_c = comp_counts.get(cname, 0.0) if has_mu else float(pos_cnt)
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
    raw_post = [_shrink_level_m(c_k, n_unfixed, nreg, alpha_val) for c_k, nreg in zip(counts, norm_regs, strict=True)]
    for (lv, _, _), prob in zip(unfixed, _project_bounded_simplex(raw_post, residual_mass), strict=True):
        lv["m_probability"] = prob
    cd["comparison_levels"] = levels
    return cd


def estimate_m_from_pairwise_labels(linker: Linker, labels_table_name: str | None = None, **kw: Any) -> Linker:
    alpha_0 = _validate_alpha_0(kw.get("alpha_0", 20.0))
    con, tbl, te, cnames, ecols, pos_cnt, need_alias = _chk_lbls(linker, labels_table_name or kw.get("labels_table"))
    before = _c.splink_table_names(linker)
    pos_tbl: str | None = None
    comps = list(getattr(_c.get_settings_obj(linker), "comparisons", None) or ())
    try:
        tgt, pos_tbl, pos_cnt = _prepare_positive_labels_target(con, tbl, te, cnames, ecols, pos_cnt, need_alias)
        nn_list = [
            [lv for lv in getattr(c, "comparison_levels", ()) if not getattr(lv, "is_null_level", False)] for c in comps
        ]
        priors = [[_c.safe_level_probabilities(lv, raw=False)[0] for lv in nn] for nn in nn_list]
        cv_lists = [[int(getattr(lv, "comparison_vector_value", -1)) for lv in nn] for nn in nn_list]
        for comp, nn in zip(comps, nn_list, strict=True):
            _validate_fixed_levels(nn, str(getattr(comp, "output_column_name", None) or ""))
        cast("Any", linker.training).estimate_m_from_pairwise_labels(tgt)
        has_mu, level_counts, comp_counts = _read_mu_nonnull_counts(con, linker, before)
        if pos_cnt > 0 and isinstance(comp_dicts := _c.linker_settings_dict(linker).get("comparisons"), list):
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
