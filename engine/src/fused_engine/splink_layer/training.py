"""Splink Layer Training, Blocking Analysis, Prior Estimation, Truth Evaluation & Charts."""

from __future__ import annotations

import contextlib
import logging
import math
import re
import threading
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

import duckdb
import splink.blocking_analysis as ba
import splink.exploratory as splink_exploratory
import sqlglot
from splink import ColumnExpression, DuckDBAPI
from sqlglot import exp

from fused_engine.sqlutil import PROHIBITED_FILE_FUNC_PATTERN, drop_rel, escape_identifier, normalize_link_mode, resolve_unique_id_col, unquote_identifier, validate_where_clause

from . import _compat as _c
from .predict import create_splink_linker
from .settings import _build_blocking_rule_creator, create_custom_blocking_rule
from .slt_scoring import drop_temp_views, union_proj_exprs, widened_union_cols

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from splink import Linker

type _Rule = str | _c.BlockingRuleCreator
type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection
logger = logging.getLogger(__name__)
SPLINK_BLOCKING_ANALYSIS_LOCK = threading.RLock()
PROB_EPSILON: float = 1e-6
_COLORS = {"red": "#D55E00", "green": "#0072B2", "black": "#e2e8f0", "grey": "#94a3b8", "gray": "#94a3b8"}
_ID_SKIP = {"unique_id", "id", "cluster_id", "source_dataset", "source", "created_at", "updated_at"}
_EVAL_M = ["f1", "accuracy", "specificity", "npv"]
_INT_SQL_TYPES = frozenset({"TINYINT", "SMALLINT", "INTEGER", "INT", "INT1", "INT2", "INT4", "INT8", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT", "INT128", "UINT128"})


def _describe_cols_types(con: _Con, target: Any) -> list[tuple[str, str]]:
    if isinstance(target, str):
        return [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {escape_identifier(target)}").fetchall()]
    return [(str(c), str(t)) for c, t in zip(target.columns, target.types, strict=True)]


def _project_union_targets(con: _Con, it_map: Mapping[str, Any], t_desc: Mapping[str, list[tuple[str, str]]], *, synth_uid: bool) -> tuple[dict[str, duckdb.DuckDBPyRelation], dict[str, tuple[str, str]]]:
    union_cols = widened_union_cols(con, list(it_map), t_desc, skip_col_low="__fuse_uid" if synth_uid else None)
    tgt_map: dict[str, duckdb.DuckDBPyRelation] = {}
    for k, v in it_map.items():
        exprs = union_proj_exprs(union_cols, t_desc[k])
        if synth_uid:
            exprs.insert(0, "row_number() OVER () AS __fuse_uid")
        proj = ", ".join(exprs)
        tgt_map[k] = con.sql(f"SELECT {proj} FROM {escape_identifier(v)}") if isinstance(v, str) else v.project(proj)
    return tgt_map, union_cols


def _build_ba_brs(engine_sqls: Sequence[Any]) -> list[Any]:
    brs: list[Any] = []
    for r in engine_sqls:
        if r and (not isinstance(r, str) or r.strip()):
            b = _build_blocking_rule_creator(r)
            brs.extend(b if isinstance(b, list) else [b])
    return brs


def _register_ba_sdfs(raw: Any, api: DuckDBAPI, use_t: list[str], kw: Mapping[str, Any]) -> tuple[list[Any], str]:
    tok, t_desc = uuid.uuid4().hex[:8], {t: _describe_cols_types(raw, t) for t in use_t}
    cfg = kw.get("cfg") if isinstance(kw.get("cfg"), Mapping) else None
    uid_col = str(kw.get("unique_id_col") or (resolve_unique_id_col(raw, use_t[0], cfg) if cfg is not None else "unique_id"))
    t_col_sets = [{c.lower() for c, _ in t_desc[t]} for t in use_t]
    synth_uid = uid_col.lower() == "__fuse_uid" or not all(uid_col.lower() in cs for cs in t_col_sets)
    eff_in = "__fuse_uid" if synth_uid else uid_col
    if len(use_t) > 1 or synth_uid:
        rels, union_cols = _project_union_targets(raw, {t: t for t in use_t}, t_desc, synth_uid=synth_uid)
        eff_uid = "__fuse_uid" if synth_uid else union_cols[eff_in.lower()][0]
        return [api.register(rels[t], dataset_display_name=t, table_name=f"_fuse_ba_{i}_{tok}") for i, t in enumerate(use_t)], eff_uid
    eff_uid = next((c for c, _ in t_desc[use_t[0]] if c.lower() == eff_in.lower()), eff_in)
    return [api.register(raw.table(t), dataset_display_name=t, table_name=f"_fuse_ba_{i}_{tok}") for i, t in enumerate(use_t)], eff_uid


@contextlib.contextmanager
def _splink_blocking_sdfs(con: object, tables: list[str], engine_sqls: Sequence[Any], kw: Mapping[str, Any]) -> Iterator[tuple[list[Any], _Rec] | None]:
    raw: Any = getattr(con, "_raw", con)
    api, lt_in = DuckDBAPI(connection=raw), normalize_link_mode(kw.get("link_type"))
    multi = lt_in in ("link", "link_only", "link_and_dedupe") and len(tables) >= 2
    lt: Any = ("link_only" if lt_in == "link" else lt_in) if multi else "dedupe_only"
    brs = _build_ba_brs(engine_sqls)
    if not brs:
        yield None
        return
    sdfs, eff_uid = _register_ba_sdfs(raw, api, tables if multi else tables[:1], kw)
    try:
        ak: _Rec = {"blocking_rules": brs, "link_type": lt, "unique_id_column_name": eff_uid, "record_sample_proportion": float(kw.get("record_sample_proportion", 1.0))}
        yield sdfs, ak
    finally:
        with contextlib.suppress(Exception):
            raw.unregister("result_df")
        drop_rel(raw, "result_df")
        _c.drop_sdfs(*sdfs, force=True)
        _c.drop_created_tables(raw, api)


def count_splink_comparisons_from_blocking_rules(con: object, tables: list[str], engine_sqls: Sequence[Any], **kw: Any) -> list[_Rec]:
    with _splink_blocking_sdfs(con, tables, engine_sqls, kw) as ctx:
        if ctx is None:
            return []
        sdfs, ak = ctx
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            return cast("list[_Rec]", ba.count_comparisons_from_blocking_rules(sdfs if len(sdfs) > 1 else sdfs[0], **ak))


def chart_comparisons_from_records(records: Sequence[Mapping[str, Any]]) -> _Rec | None:
    """Render Splink's cumulative blocking comparisons chart from precomputed records without re-scanning DuckDB."""
    if not records:
        return None
    return normalize_splink_chart_spec(_c.CumulativeBlockingRuleComparisonsGeneratedChart(list(records)))


def _format_table_where(where_sql: str, t_cols: set[str], t_idx: int, multi: bool) -> str:  # noqa: C901  # ponytail: split when next touched
    if not where_sql or not where_sql.strip():
        return "1=1"
    try:
        parsed = sqlglot.parse_one(where_sql, read="duckdb")
    except Exception:
        return where_sql
    conjs = list(parsed.flatten()) if isinstance(parsed, exp.And) else [parsed]
    kept = []
    for c in conjs:
        c_copy = c.copy()
        col_nodes = list(c_copy.find_all(exp.Column))
        valid = True
        for col in col_nodes:
            tbl = (col.table or "").lower()
            name = col.name.lower()
            if multi:
                if tbl in ("l", "left") and t_idx != 0:
                    valid = False
                    break
                if tbl in ("r", "right") and t_idx != 1:
                    valid = False
                    break
                if name.endswith("_l"):
                    if t_idx != 0:
                        valid = False
                        break
                    name = name[:-2]
                    col.set("this", exp.to_identifier(col.name[:-2]))
                elif name.endswith("_r"):
                    if t_idx != 1:
                        valid = False
                        break
                    name = name[:-2]
                    col.set("this", exp.to_identifier(col.name[:-2]))
            else:
                if name.endswith(("_l", "_r")):
                    name = name[:-2]
                    col.set("this", exp.to_identifier(col.name[:-2]))
            col.set("table", None)
            if name not in t_cols:
                valid = False
                break
        if valid:
            kept.append(c_copy.sql("duckdb"))
    return " AND ".join(kept) if kept else "1=1"


def compute_splink_n_largest_blocks(con: object, table_name: str | Sequence[str], engine_sql: str, where_valid: str, n_keys: int, **kw: Any) -> list[tuple[str, int]]:
    raw: Any = getattr(con, "_raw", con)
    api, n_largest = DuckDBAPI(connection=raw), int(kw.get("n_largest", 10))
    lt = normalize_link_mode(kw.get("link_type"), default="link_and_dedupe")
    tbls = [table_name] if isinstance(table_name, str) else list(table_name)
    t_desc = {t: _describe_cols_types(raw, t) for t in tbls}
    union_cols = widened_union_cols(raw, tbls, t_desc)
    multi = len(tbls) > 1
    queries: list[str] = []
    for i, t in enumerate(tbls):
        t_cols = {cname.lower() for cname, _ in t_desc[t]}
        w_t = _format_table_where(where_valid, t_cols, i, multi)
        proj = union_proj_exprs(union_cols, t_desc[t])
        queries.append(f"SELECT {', '.join(proj)} FROM {escape_identifier(t)} WHERE {w_t}")
    two_link, tok = (lt in ("link", "link_only") and len(tbls) == 2), uuid.uuid4().hex[:8]
    sdfs = (
        [api.register(raw.sql(q), dataset_display_name=t, table_name=f"_fuse_sk_{i}_{tok}") for i, (t, q) in enumerate(zip(tbls, queries, strict=True))]
        if two_link
        else [api.register(raw.sql(" UNION ALL ".join(queries)), table_name=f"_fuse_sk_{tok}")]
    )
    bsdf = None
    try:
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            br = create_custom_blocking_rule(engine_sql, arrays_to_explode=kw.get("arrays_to_explode"))
            bsdf = ba.n_largest_blocks(sdfs if two_link else sdfs[0], blocking_rule=br, link_type="link_only" if two_link else "dedupe_only", n_largest=n_largest)
            rows = bsdf.as_record_list()
        if not rows:
            return []
        kcols = [f"key_{i}" for i in range(n_keys) if f"key_{i}" in rows[0]] or [k for k in rows[0] if k.startswith("key_")]
        return [(ks, int(r["count_l"]) + int(r["count_r"]) if two_link else max(int(r["count_l"]), int(r["count_r"]))) for r in rows if (ks := " - ".join(str(r[k]) for k in kcols)) not in ("None", "NULL", "null", "")]
    finally:
        _c.drop_sdfs(bsdf, *sdfs, force=True)
        _c.drop_created_tables(raw, api)


def _clamp(val: float) -> float:
    return max(PROB_EPSILON, min(1.0 - PROB_EPSILON, float(val)))


def _fixed_m_probability_mass(fixed_levels: Sequence[tuple[Any, float | None]], comparison_name: str) -> float:
    probabilities: list[float] = []
    for _, probability in fixed_levels:
        if probability is None or not math.isfinite(float(probability)) or not 0.0 <= float(probability) <= 1.0:
            raise ValueError(f"Fixed m probabilities for comparison '{comparison_name}' must be finite values in [0, 1].")
        probabilities.append(float(probability))
    mass = sum(probabilities)
    if mass > 1.0:
        raise ValueError(f"Fixed m probabilities for comparison '{comparison_name}' sum to more than 1.0.")
    return mass


def clamp_linker_probabilities(linker: Linker) -> None:
    so = getattr(linker, "_settings_obj", None)
    if so is not None and isinstance(rp := getattr(so, "_probability_two_random_records_match", None), (int, float)):
        so._probability_two_random_records_match = max(1e-9, min(1.0 - 1e-9, float(rp)))
    for comp in getattr(so, "comparisons", None) or ():
        levels = list(getattr(comp, "comparison_levels", ()))
        non_null_levels = [lv for lv in levels if not getattr(lv, "is_null_level", False)]
        fixed_levels = [(lv, _c.safe_level_probabilities(lv)[0]) for lv in non_null_levels if getattr(lv, "_fix_m_probability", False)]
        fixed_mass = _fixed_m_probability_mass(fixed_levels, str(getattr(comp, "output_column_name", None) or "")) if fixed_levels else 0.0
        free_levels = [lv for lv in non_null_levels if not getattr(lv, "_fix_m_probability", False)] if fixed_levels else []
        for lv in levels:
            m, u = _c.safe_level_probabilities(lv)
            if u is not None:
                _c.set_level_probability(lv, "u", _clamp(u))
            if m is not None and (not fixed_levels or getattr(lv, "is_null_level", False)):
                _c.set_level_probability(lv, "m", _clamp(m))
        if fixed_levels and free_levels and all(_c.safe_level_probabilities(lv)[0] is not None for lv in free_levels):
            residual_mass = 1.0 - fixed_mass
            free_m = [_clamp(float(_c.safe_level_probabilities(lv)[0])) for lv in free_levels]
            free_total = sum(free_m)
            normalized = [residual_mass / len(free_levels)] * len(free_levels) if free_total == 0.0 else [residual_mass * probability / free_total for probability in free_m]
            for lv, probability in zip(free_levels, normalized, strict=True):
                _c.set_level_probability(lv, "m", probability)


def estimate_u_using_random_sampling(linker: Linker, max_pairs: int | float = 5_000_000, seed: int | None = 42, **kw: Any) -> None:
    before, con = _c.splink_table_names(linker), _c.get_linker_duckdb_con(linker)
    try:
        linker.training.estimate_u_using_random_sampling(max_pairs=float(max(1, max_pairs)), seed=seed, min_count_per_level=int(kw.get("min_count_per_level", 10)), num_chunks=int(kw.get("num_chunks", 1)))
        clamp_linker_probabilities(linker)
    finally:
        if con is not None:
            _c.drop_created_tables(con, linker, before)


def estimate_parameters_using_expectation_maximisation(linker: Linker, blocking_rule: _Rule | None = None, **kw: Any) -> Any:  # noqa: C901  # ponytail: split when next touched
    if (rule := blocking_rule if blocking_rule is not None else kw.get("training_rule")) is None:
        raise ValueError("A blocking_rule or training_rule must be provided for EM estimation.")
    built = _build_blocking_rule_creator(rule)
    raw_brs = built if isinstance(built, list) else [built]
    branches = [b for b in raw_brs if not getattr(b, "arrays_to_explode", None)] or raw_brs
    if (ts := getattr(getattr(linker, "_settings_obj", None), "training_settings", None)) is not None:
        if (mi := kw.get("max_iterations")) is not None:
            ts.max_iterations = mi
        if (tol := kw.get("tolerance")) is not None:
            ts.em_convergence = tol
    ek: _Rec = {
        "fix_u_probabilities": bool(kw.get("fix_u_probabilities", True)),
        "fix_m_probabilities": bool(kw.get("fix_m_probabilities", False)),
        "max_pairs": float(kw["max_pairs"]) if kw.get("max_pairs") is not None else None,
        "record_sample_proportion": float(kw.get("record_sample_proportion", 1.0)),
        "fix_probability_two_random_records_match": bool(kw.get("fix_probability_two_random_records_match", False)),
        "estimate_without_term_frequencies": bool(kw.get("estimate_without_term_frequencies", True)),
    }
    before, con, sess = _c.splink_table_names(linker), _c.get_linker_duckdb_con(linker), None
    try:
        for norm_rule in branches:
            rule_arg = getattr(norm_rule, "sql_condition", None) or getattr(norm_rule, "rule_sql", None) or norm_rule
            try:
                sess = linker.training.estimate_parameters_using_expectation_maximisation(norm_rule, **ek)
            except _c.EMTrainingException as e:
                raise ValueError(f"EM training failed on rule '{rule_arg}': {e}") from e
            except _c.SplinkException as e:
                if "__splink__agreement_pattern_counts" in str(e) and "count(*) as agreement_pattern_count" in str(e):
                    continue
                raise ValueError(f"Splink training exception: {e}") from e
        clamp_linker_probabilities(linker)
        return sess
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
        cnt = int((con.execute(f"SELECT count(*) FROM {te}").fetchone() or (0,))[0])
    except Exception as e:
        raise ValueError(f"Failed to query labels table '{tbl}': {e}") from e
    if cnt == 0:
        raise ValueError(f"Labels table '{tbl}' contains 0 records.")
    ci = con.execute(f"DESCRIBE {te}").fetchall()
    cnames = {str(r[0]).lower() for r in ci}
    so = getattr(linker, "_settings_obj", None)
    cis = getattr(so, "column_info_settings", None)
    uid_col = str(getattr(cis, "unique_id_column_name", None) or getattr(so, "unique_id_column_name", None) or "unique_id")
    src_col = str(getattr(cis, "source_dataset_column_name", None) or getattr(so, "source_dataset_column_name", None) or "source_dataset")
    alias_map: dict[str, str] = {}
    if uid_col.lower() != "unique_id" and f"{uid_col.lower()}_l" not in cnames and f"{uid_col.lower()}_r" not in cnames and "unique_id_l" in cnames and "unique_id_r" in cnames:
        alias_map.update(unique_id_l=f"{uid_col}_l", unique_id_r=f"{uid_col}_r")
    if src_col.lower() != "source_dataset" and f"{src_col.lower()}_l" not in cnames and f"{src_col.lower()}_r" not in cnames and "source_dataset_l" in cnames and "source_dataset_r" in cnames:
        alias_map.update(source_dataset_l=f"{src_col}_l", source_dataset_r=f"{src_col}_r")
    need_alias = bool(alias_map)
    ecols = ", ".join(f"{escape_identifier(cn)} AS {escape_identifier(alias_map[cn.lower()])}" if cn.lower() in alias_map else escape_identifier(cn) for r in ci if (cn := str(r[0])))
    return con, tbl, te, cnames, ecols, cnt, need_alias


type _SavedLevelPrior = tuple[Any, Any, Any, list[Any]]


def _read_mu_nonnull_counts(con: _Con, linker: Linker, before: set[str]) -> tuple[bool, dict[tuple[str, int], float], dict[str, float]]:
    mu_tbls = sorted(t for t in (_c.splink_table_names(linker) - before) if t.startswith("__splink__m_u_counts_"))
    level_counts: dict[tuple[str, int], float] = {}
    comp_counts: dict[str, float] = {}
    for mt in mu_tbls:
        q = (
            f"SELECT output_column_name, CAST(comparison_vector_value AS INTEGER), COALESCE(SUM(m_count), 0.0) "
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


def _prepare_positive_labels_target(con: _Con, tbl: str, te: str, cnames: set[str], ecols: str, pos_cnt: int, need_alias: bool) -> tuple[str, str | None, int]:
    if "clerical_match_score" not in cnames and not need_alias:
        return tbl, None, pos_cnt
    pos_tbl = f"_fuse_pos_labels_{uuid.uuid4().hex[:8]}"
    pe = escape_identifier(pos_tbl)
    where_sql = " WHERE TRY_CAST(clerical_match_score AS DOUBLE) = 1.0" if "clerical_match_score" in cnames else ""
    con.execute(f"CREATE OR REPLACE TEMP TABLE {pe} AS SELECT {ecols} FROM {te}{where_sql}")
    if "clerical_match_score" in cnames:
        pos_cnt = int((con.execute(f"SELECT count(*) FROM {pe}").fetchone() or (0,))[0])
        if pos_cnt == 0:
            raise ValueError(f"Labels table '{tbl}' has 0 clerical_match_score = 1.0 rows.")
    return pos_tbl, pos_tbl, pos_cnt


def _snapshot_level_priors(nn_list: Sequence[Sequence[Any]]) -> tuple[list[_SavedLevelPrior], list[list[float | None]]]:
    saved: list[_SavedLevelPrior] = []
    priors: list[list[float | None]] = []
    for nn in nn_list:
        comp_priors: list[float | None] = []
        for lv in nn:
            dict_m = (getattr(lv, "_comparison_level_dict", None) or {}).get("m_probability")
            trained_m = list(getattr(lv, "_trained_m_probabilities", ()))
            saved.append((lv, getattr(lv, "_m_probability", None), dict_m, trained_m))
            comp_priors.append(_c.safe_level_probabilities(lv, raw=False)[0])
        priors.append(comp_priors)
    return saved, priors


def _restore_level_priors(saved_priors: Sequence[_SavedLevelPrior]) -> None:
    for lv, raw_m, dict_m, trained_m in saved_priors:
        lv._m_probability = raw_m
        lv._trained_m_probabilities = trained_m
        if isinstance(d := getattr(lv, "_comparison_level_dict", None), dict):
            if dict_m is not None:
                d["m_probability"] = dict_m
            else:
                d.pop("m_probability", None)


def _shrink_level_m(c_k: float, n_c: float, reg: float, alpha_0: float) -> float:
    if n_c <= 0.0:
        return reg
    if alpha_0 <= 0.0:
        return c_k / n_c
    return (c_k + alpha_0 * reg) / (n_c + alpha_0)


def _apply_dirichlet_m_shrinkage(
    comps: Sequence[Any], nn_list: Sequence[Sequence[Any]], priors: Sequence[Sequence[float | None]], *, has_mu: bool, level_counts: Mapping[tuple[str, int], float], comp_counts: Mapping[str, float], pos_cnt: int, alpha_0: float
) -> None:
    for comp, nn, pr in zip(comps, nn_list, priors, strict=True):
        cname = str(getattr(comp, "output_column_name", None) or "")
        n_c = comp_counts.get(cname, 0.0) if has_mu else float(pos_cnt)
        kl = max(1, len(nn))
        fixed_levels = [(lv, pv) for lv, pv in zip(nn, pr, strict=True) if getattr(lv, "_fix_m_probability", False)]
        if not fixed_levels:
            for lv, pv in zip(nn, pr, strict=True):
                reg = pv if pv is not None else (1.0 / kl)
                cvv = int(getattr(lv, "comparison_vector_value", -1))
                c_k = level_counts.get((cname, cvv), 0.0) if has_mu else n_c * float(_c.safe_level_probabilities(lv, raw=True)[0] or 0.0)
                clamped = _clamp(_shrink_level_m(c_k, n_c, reg, alpha_0))
                _c.set_level_probability(lv, "m", clamped)
                lv._trained_m_probabilities = [{"probability": clamped, "description": "estimate m from pairwise labels", "m_or_u": "m"}]
            continue

        fixed_mass = _fixed_m_probability_mass(fixed_levels, cname)

        free_levels = [(lv, pv) for lv, pv in zip(nn, pr, strict=True) if not getattr(lv, "_fix_m_probability", False)]
        if not free_levels:
            continue

        free_priors = [pv if pv is not None else (1.0 / kl) for _, pv in free_levels]
        prior_total = sum(free_priors)
        conditional_priors = [p / prior_total for p in free_priors] if prior_total > 0.0 else [1.0 / len(free_levels)] * len(free_levels)
        free_counts = []
        for lv, _ in free_levels:
            cvv = int(getattr(lv, "comparison_vector_value", -1))
            c_k = level_counts.get((cname, cvv), 0.0) if has_mu else n_c * float(_c.safe_level_probabilities(lv, raw=True)[0] or 0.0)
            free_counts.append(c_k)

        free_n = sum(free_counts)
        residual_mass = 1.0 - fixed_mass
        for (lv, _), c_k, conditional_prior in zip(free_levels, free_counts, conditional_priors, strict=True):
            clamped = _clamp(residual_mass * _shrink_level_m(c_k, free_n, conditional_prior, alpha_0))
            _c.set_level_probability(lv, "m", clamped)
            lv._trained_m_probabilities = [{"probability": clamped, "description": "estimate m from pairwise labels", "m_or_u": "m"}]


def estimate_m_from_pairwise_labels(linker: Linker, labels_table_name: str | None = None, **kw: Any) -> None:
    alpha_0 = float(kw.get("alpha_0", 20.0))
    con, tbl, te, cnames, ecols, pos_cnt, need_alias = _chk_lbls(linker, labels_table_name or kw.get("labels_table"))
    before = _c.splink_table_names(linker)
    pos_tbl: str | None = None
    comps = list(getattr(getattr(linker, "_settings_obj", None), "comparisons", None) or ())
    try:
        tgt, pos_tbl, pos_cnt = _prepare_positive_labels_target(con, tbl, te, cnames, ecols, pos_cnt, need_alias)
        nn_list = [[lv for lv in getattr(c, "comparison_levels", ()) if not getattr(lv, "is_null_level", False)] for c in comps]
        saved_priors, priors = _snapshot_level_priors(nn_list)
        for comp, nn, prior in zip(comps, nn_list, priors, strict=True):
            _fixed_m_probability_mass(
                [(lv, pv) for lv, pv in zip(nn, prior, strict=True) if getattr(lv, "_fix_m_probability", False)],
                str(getattr(comp, "output_column_name", None) or ""),
            )
        try:
            cast("Any", linker.training).estimate_m_from_pairwise_labels(tgt)
            has_mu, level_counts, comp_counts = _read_mu_nonnull_counts(con, linker, before)
            if pos_cnt > 0:
                _apply_dirichlet_m_shrinkage(comps, nn_list, priors, has_mu=has_mu, level_counts=level_counts, comp_counts=comp_counts, pos_cnt=pos_cnt, alpha_0=alpha_0)
            clamp_linker_probabilities(linker)
        except Exception:
            _restore_level_priors(saved_priors)
            raise
    finally:
        drop_rel(con, pos_tbl)
        _c.drop_created_tables(con, linker, before)


def _is_id_like_col(col: str) -> bool:
    lo = col.lower()
    return lo in {"unique_id", "id", "uid", "__row", "rec_id", "record_id", "pk"} or lo.endswith(("_id", "_uid", "_key", "_pk"))


def _resolve_prior_uid(con: _Con, table_name: str, cl: dict[str, str], kw: dict[str, Any]) -> str | None:
    if isinstance(raw_kw := kw.get("unique_id_column_name"), str) and raw_kw.strip() and (hit := cl.get(raw_kw.strip().lower())):
        return hit
    if hit := cl.get("unique_id") or cl.get("id"):
        return hit
    cfg = kw.get("cfg") if isinstance(kw.get("cfg"), Mapping) else None
    cand = resolve_unique_id_col(con, table_name, cfg)
    if (cfg is not None or _is_id_like_col(cand)) and (hit := cl.get(cand.lower())):
        return hit
    return None


def _build_prior_targets(con: _Con, table_name: str, cols: list[str], cl: dict[str, str], kw: dict[str, Any]) -> tuple[str, Any, str]:
    uc = _resolve_prior_uid(con, table_name, cl, kw)
    input_tables, link_type = kw.get("input_tables"), normalize_link_mode(kw.get("link_type"))
    if isinstance(input_tables, Mapping):
        it_map: dict[str, Any] = dict(input_tables)
    elif isinstance(input_tables, (list, tuple)):
        it_map = {str(t): t for t in input_tables}
    else:
        it_map = {}
    if len(it_map) > 1:
        t_desc = {k: _describe_cols_types(con, v) for k, v in it_map.items()}
        if uc is not None and not all(uc.lower() in {c.lower() for c, _ in cs} for cs in t_desc.values()):
            uc = None
        lt = "link_only" if link_type in ("link", "link_only", "dedupe_only", "dedupe") else link_type
        synth_uid = uc is None
        tgt_map, union_cols = _project_union_targets(con, it_map, t_desc, synth_uid=synth_uid)
        eff_uc = "__fuse_uid" if synth_uid or uc is None else union_cols[uc.lower()][0]
        return eff_uc, tgt_map, lt
    if uc is not None:
        return uc, table_name, "dedupe_only"
    return "__fuse_uid", {"_prior": con.sql(f"SELECT row_number() OVER () AS __fuse_uid, {', '.join(escape_identifier(c) for c in cols)} FROM {escape_identifier(table_name)}")}, "dedupe_only"


def estimate_probability_two_random_records_match(con: _Con, table_name: str, deterministic_matching_rules: Any = None, recall: float = 1.0, **kw: Any) -> float:  # noqa: C901  # ponytail: split when next touched
    rsp, input_tables = float(kw.get("record_sample_proportion", 1.0)), kw.get("input_tables")
    if not (0.0 < recall <= 1.0) or not (0.0 < rsp <= 1.0):
        raise ValueError(f"{'recall' if not (0.0 < recall <= 1.0) else 'record_sample_proportion'} must be in (0.0, 1.0]")
    esc = escape_identifier(table_name)
    try:
        tot = int((con.execute(f"SELECT count(*) FROM {esc}").fetchone() or (0,))[0])
    except Exception as e:
        raise ValueError(f"Failed to query table '{table_name}': {e}") from e
    if tot == 0:
        raise ValueError(f"Table '{table_name}' contains 0 records.")
    if tot == 1 and not (isinstance(input_tables, (dict, list, tuple)) and len(input_tables) > 1):
        return 1e-9
    cols = [str(r[0]) for r in con.execute(f"DESCRIBE {esc}").fetchall()]
    cl = {c.lower(): c for c in cols}
    if (dr := deterministic_matching_rules) is None:
        c = cl.get("surname") or cl.get("email") or next((x for x in cols if x.lower() not in _ID_SKIP), None)
        raw_rules: list[Any] = [f"l.{escape_identifier(c)} = r.{escape_identifier(c)}"] if c else []
    else:
        raw_rules = [dr] if isinstance(dr, (str, _c.BlockingRuleCreator, dict)) else list(dr)
    rules = [x for r in raw_rules if r and (not isinstance(r, str) or r.strip()) and (b := _build_blocking_rule_creator(r)) for x in (b if isinstance(b, list) else [b])]
    if not rules:
        return 1e-9
    uc, tgt, lt = _build_prior_targets(con, table_name, cols, cl, kw)
    lnk = None
    try:
        lnk = create_splink_linker(con, tgt, {"link_type": lt, "unique_id_column_name": uc, "comparisons": []}, validate_settings=False)
        try:
            with SPLINK_BLOCKING_ANALYSIS_LOCK:
                lnk.training.estimate_probability_two_random_records_match(rules, recall=recall, record_sample_proportion=1.0 if tot <= 100_000 else rsp)
        except ValueError as ve:
            if "recall must be at least" in str(ve):
                return 1.0 - 1e-9
            raise
        rp = getattr(getattr(lnk, "_settings_obj", None), "_probability_two_random_records_match", None)
        return float(max(1e-9, min(1.0 - 1e-9, float(rp) if isinstance(rp, (int, float)) else 0.0001)))
    except Exception as exc:
        if re.search(r"\b1\s*=\s*0\b", " ".join(getattr(r, "sql_condition", None) or str(r) for r in rules)):
            return 1e-9
        logger.warning("Prior estimation failed: %s; falling back to 0.001", exc)
        return 0.001
    finally:
        with contextlib.suppress(Exception):
            getattr(con, "_raw", con).unregister("result_df")
        drop_rel(con, "result_df")
        if lnk is not None:
            caller_tbls = {table_name, *(input_tables.values() if isinstance(input_tables, dict) else (input_tables if isinstance(input_tables, (list, tuple, set)) else ()))}
            for s in (getattr(lnk, "_input_tables_dict", None) or {}).values():
                if getattr(s, "physical_name", None) not in caller_tbls:
                    _c.drop_sdfs(s, force=True)
        _c.drop_created_tables(con, lnk)


def compute_splink_truth_space_from_scored(con: _Con, labels_with_predictions_sql: str, **kw: Any) -> list[_Rec]:
    api, sdf = DuckDBAPI(connection=getattr(con, "_raw", con)), None
    with SPLINK_BLOCKING_ANALYSIS_LOCK:
        con.execute(f"CREATE OR REPLACE TEMP TABLE __splink__labels_with_predictions AS {labels_with_predictions_sql}")
        try:
            if not (cnt := con.execute("SELECT COUNT(*) FROM __splink__labels_with_predictions").fetchone()) or int(cnt[0]) == 0:
                return []
            desc = con.execute("DESCRIBE __splink__labels_with_predictions").fetchall()
            if "found_by_blocking_rules" not in {str(r[0]).lower() for r in desc}:
                con.execute(f"CREATE OR REPLACE TEMP TABLE __splink__labels_with_predictions AS SELECT {', '.join(escape_identifier(str(r[0])) for r in desc)}, TRUE AS found_by_blocking_rules FROM __splink__labels_with_predictions")
            pipe = _c.CTEPipeline()
            pipe.enqueue_list_of_sqls(_c.truth_space_sqls(0.5, kw.get("match_weight_round_to_nearest", 0.1), kw.get("total_labels"), True))
            sdf = api.sql_pipeline_to_splink_dataframe(pipe)
            return sdf.as_record_list()
        finally:
            _c.drop_sdfs(sdf)
            drop_rel(con, "__splink__labels_with_predictions")


def _clean_metric_float(v: float) -> float:
    return round(0.0 if math.isnan(v) or math.isinf(v) else v, 6)


def _compute_pr_auc(val: Sequence[_Rec]) -> float:
    pr_prev = 0.0
    raw_auc = 0.0
    for r in sorted(val, key=lambda x: float(x["truth_threshold"]), reverse=True):
        rv = float(r.get("recall") or 0.0)
        dm = float(r.get("tp") or 0.0) + float(r.get("fp") or 0.0)
        pv = float(r.get("precision") or 0.0) if dm > 0.0 else 1.0
        if not math.isnan(rv) and not math.isnan(pv) and rv > pr_prev:
            raw_auc += (rv - pr_prev) * pv
            pr_prev = rv
    return round(max(0.0, min(1.0, raw_auc)), 6)


def extract_truth_space_metrics_at_threshold(recs: list[_Rec], threshold_weight: float | None = 0.0) -> dict[str, float]:
    ftw = float(threshold_weight) if threshold_weight is not None else 0.0
    ks = ("precision", "recall", "f1", "f0_5", "f2", "mcc", "pr_auc", "max_f1", "optimal_threshold_weight")
    zero = dict(zip(ks, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ftw), strict=True))
    if not recs:
        return zero
    val = [r for r in recs if r.get("truth_threshold") is not None]
    if not val:
        return zero
    auc = _compute_pr_auc(val)
    bf1 = max(val, key=lambda r: _clean_metric_float(float(r.get("f1") or 0.0)))
    mf1 = _clean_metric_float(float(bf1.get("f1") or 0.0))
    otw = round(float(bf1["truth_threshold"]), 4)
    target_tw = otw if threshold_weight is None else ftw
    qual = [r for r in val if float(r["truth_threshold"]) >= target_tw]
    if not qual:
        return {**zero, "pr_auc": auc, "max_f1": mf1, "optimal_threshold_weight": otw}
    row = min(qual, key=lambda r: float(r["truth_threshold"]))
    if float(row.get("p") or 0.0) <= 0.0:
        return {**zero, "pr_auc": auc, "max_f1": mf1, "optimal_threshold_weight": otw}
    denom = float(row.get("tp") or 0.0) + float(row.get("fp") or 0.0)
    pr = float(row.get("precision") or 0.0) if denom > 0.0 else 0.0
    vals = (
        _clean_metric_float(pr),
        _clean_metric_float(float(row.get("recall") or 0.0)),
        _clean_metric_float(float(row.get("f1") or 0.0)),
        _clean_metric_float(float(row.get("f0_5") or 0.0)),
        _clean_metric_float(float(row.get("f2") or 0.0)),
        _clean_metric_float(float(row.get("phi") or 0.0)),
        auc,
        mf1,
        otw,
    )
    return dict(zip(ks, vals, strict=True))


def _normalize_band_populations(band_populations: Mapping[int, int | float] | Sequence[int | float]) -> dict[int, float]:
    if isinstance(band_populations, Mapping):
        return {int(k): float(v) for k, v in band_populations.items()}
    return {idx: float(v) for idx, v in enumerate(band_populations)}


def _ht_truth_space_query_sql(pops_sql: str, fb_expr: str, band_expr: str, threshold_actual: float, tt_adj_expr: str) -> str:
    return (
        f"WITH band_pops AS ({pops_sql}), "
        f"decided_obs AS ("
        f"SELECT {band_expr} AS band_id, CAST(clerical_match_score AS DOUBLE) AS clerical_match_score, "
        f"CAST(match_weight AS DOUBLE) AS match_weight, {fb_expr} AS found_by_blocking_rules "
        f"FROM __fuse_ht_labels_with_predictions WHERE clerical_match_score IS NOT NULL AND match_weight IS NOT NULL"
        f"), "
        f"band_counts AS (SELECT band_id, COUNT(*)::DOUBLE AS n_decided FROM decided_obs GROUP BY band_id), "
        f"band_weights AS ("
        f"SELECT bc.band_id, CASE WHEN bc.n_decided > 0.0 THEN COALESCE(bp.n_pop, bc.n_decided) / bc.n_decided ELSE 0.0::DOUBLE END AS ht_weight "
        f"FROM band_counts bc LEFT JOIN band_pops bp ON bp.band_id = bc.band_id"
        f"), "
        f"weighted_obs AS ("
        f"SELECT {tt_adj_expr} AS truth_threshold_adj, bw.ht_weight AS ht_weight, "
        f"CASE WHEN d.clerical_match_score >= {threshold_actual} THEN bw.ht_weight ELSE 0.0::DOUBLE END AS w_pos, "
        f"CASE WHEN d.clerical_match_score >= {threshold_actual} THEN 0.0::DOUBLE ELSE bw.ht_weight END AS w_neg "
        f"FROM decided_obs d INNER JOIN band_weights bw ON bw.band_id = d.band_id"
        f"), "
        f"grouped AS ("
        f"SELECT truth_threshold_adj AS truth_threshold, SUM(ht_weight) AS w_total_row, SUM(w_pos) AS w_pos, SUM(w_neg) AS w_neg "
        f"FROM weighted_obs GROUP BY truth_threshold_adj"
        f"), "
        f"truth_stats AS ("
        f"SELECT truth_threshold, SUM(w_total_row) OVER () AS total_clerical_labels, SUM(w_pos) OVER () AS p, SUM(w_neg) OVER () AS n, "
        f"SUM(w_pos) OVER (ORDER BY truth_threshold DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS tp, "
        f"SUM(w_neg) OVER (ORDER BY truth_threshold DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS fp, "
        f"COALESCE(SUM(w_pos) OVER (ORDER BY truth_threshold ASC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0.0::DOUBLE) AS fn, "
        f"COALESCE(SUM(w_neg) OVER (ORDER BY truth_threshold ASC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0.0::DOUBLE) AS tn "
        f"FROM grouped"
        f") "
        f"SELECT truth_threshold, "
        f"CASE WHEN truth_threshold >= 0.0 THEN 1.0::DOUBLE / (1.0::DOUBLE + POWER(2.0::DOUBLE, -truth_threshold)) "
        f"ELSE POWER(2.0::DOUBLE, truth_threshold) / (1.0::DOUBLE + POWER(2.0::DOUBLE, truth_threshold)) END AS match_probability, "
        f"CAST(total_clerical_labels AS DOUBLE) AS total_clerical_labels, CAST(p AS DOUBLE) AS p, CAST(n AS DOUBLE) AS n, "
        f"CAST(tp AS DOUBLE) AS tp, CAST(tn AS DOUBLE) AS tn, CAST(fp AS DOUBLE) AS fp, CAST(fn AS DOUBLE) AS fn, "
        f'CASE WHEN total_clerical_labels <= 0.0 THEN 0.0::DOUBLE ELSE CAST(p / total_clerical_labels AS DOUBLE) END AS "P_rate", '
        f'CASE WHEN total_clerical_labels <= 0.0 THEN 0.0::DOUBLE ELSE CAST(n / total_clerical_labels AS DOUBLE) END AS "N_rate", '
        f"CASE WHEN p <= 0.0 THEN 0.0::DOUBLE ELSE CAST(tp / p AS DOUBLE) END AS tp_rate, "
        f"CASE WHEN n <= 0.0 THEN 0.0::DOUBLE ELSE CAST(tn / n AS DOUBLE) END AS tn_rate, "
        f"CASE WHEN n <= 0.0 THEN 0.0::DOUBLE ELSE CAST(fp / n AS DOUBLE) END AS fp_rate, "
        f"CASE WHEN p <= 0.0 THEN 0.0::DOUBLE ELSE CAST(fn / p AS DOUBLE) END AS fn_rate, "
        f"CASE WHEN (tp + fp) <= 0.0 THEN 1.0::DOUBLE ELSE CAST(tp / (tp + fp) AS DOUBLE) END AS precision, "
        f"CASE WHEN p <= 0.0 THEN 0.0::DOUBLE ELSE CAST(tp / p AS DOUBLE) END AS recall, "
        f"CASE WHEN n <= 0.0 THEN 0.0::DOUBLE ELSE CAST(tn / n AS DOUBLE) END AS specificity, "
        f"CASE WHEN (tn + fn) <= 0.0 THEN 1.0::DOUBLE ELSE CAST(tn / (tn + fn) AS DOUBLE) END AS npv, "
        f"CASE WHEN (p + n) <= 0.0 THEN 0.0::DOUBLE ELSE CAST((tp + tn) / (p + n) AS DOUBLE) END AS accuracy, "
        f"CASE WHEN (2.0 * tp + fn + fp) <= 0.0 THEN 0.0::DOUBLE ELSE CAST((2.0 * tp) / (2.0 * tp + fn + fp) AS DOUBLE) END AS f1, "
        f"CASE WHEN (5.0 * tp + 4.0 * fn + fp) <= 0.0 THEN 0.0::DOUBLE ELSE CAST((5.0 * tp) / (5.0 * tp + 4.0 * fn + fp) AS DOUBLE) END AS f2, "
        f"CASE WHEN (1.25 * tp + 0.25 * fn + fp) <= 0.0 THEN 0.0::DOUBLE ELSE CAST((1.25 * tp) / (1.25 * tp + 0.25 * fn + fp) AS DOUBLE) END AS f0_5, "
        f"CASE WHEN ((4.0 * tp * tn) + ((tp + tn) * (fp + fn))) <= 0.0 THEN 0.0::DOUBLE ELSE CAST((4.0 * tp * tn) / ((4.0 * tp * tn) + ((tp + tn) * (fp + fn))) AS DOUBLE) END AS p4, "
        f"CASE WHEN (tn + fn) <= 0.0 OR (tp + fp) <= 0.0 OR p <= 0.0 OR n <= 0.0 THEN 0.0::DOUBLE "
        f"ELSE CAST(((tp * tn) - (fp * fn)) / SQRT((tp + fp) * p * n * (tn + fn)) AS DOUBLE) END AS phi "
        f"FROM truth_stats WHERE truth_threshold >= -998.0::DOUBLE ORDER BY truth_threshold ASC"
    )


def compute_horvitz_thompson_truth_space_from_scored(con: _Con, scored_with_bands_sql: str, band_populations: Mapping[int, int | float] | Sequence[int | float], **kw: Any) -> list[_Rec]:
    pops = _normalize_band_populations(band_populations)
    if pops:
        vals_sql = ", ".join(f"({int(b)}::INTEGER, {float(n)}::DOUBLE)" for b, n in sorted(pops.items()))
        pops_sql = f"SELECT v.band_id, v.n_pop FROM (VALUES {vals_sql}) AS v(band_id, n_pop)"
    else:
        pops_sql = "SELECT NULL::INTEGER AS band_id, NULL::DOUBLE AS n_pop WHERE 1=0"
    threshold_actual = float(kw.get("threshold_actual", 0.5))
    r_near = kw.get("match_weight_round_to_nearest")
    tt_expr = f"(CAST({float(r_near)} AS DOUBLE) * ROUND(d.match_weight / CAST({float(r_near)} AS DOUBLE)))" if r_near is not None else "d.match_weight"
    unblocked_zero = bool(kw.get("positives_not_captured_by_blocking_rules_scored_as_zero", True))
    tt_adj_expr = f"CASE WHEN d.found_by_blocking_rules THEN {tt_expr} ELSE -999.0::DOUBLE END" if unblocked_zero else tt_expr
    with SPLINK_BLOCKING_ANALYSIS_LOCK:
        con.execute(f"CREATE OR REPLACE TEMP TABLE __fuse_ht_labels_with_predictions AS {scored_with_bands_sql}")
        try:
            cnt = con.execute("SELECT COUNT(*) FROM __fuse_ht_labels_with_predictions").fetchone()
            if not cnt or int(cnt[0]) == 0:
                return []
            cset = {str(r[0]).lower() for r in con.execute("DESCRIBE __fuse_ht_labels_with_predictions").fetchall()}
            fb_expr = "CAST(found_by_blocking_rules AS BOOLEAN)" if "found_by_blocking_rules" in cset else "TRUE"
            band_expr = "CAST(band_id AS INTEGER)" if "band_id" in cset else "0::INTEGER"
            if any(v > 0.0 for v in pops.values()):
                missing_sql = (
                    f"SELECT 1 FROM ({pops_sql}) bp "
                    f"LEFT JOIN (SELECT {band_expr} AS band_id, COUNT(*) AS n_decided FROM __fuse_ht_labels_with_predictions "
                    f"WHERE clerical_match_score IS NOT NULL AND match_weight IS NOT NULL GROUP BY 1) bc "
                    f"ON bc.band_id = bp.band_id WHERE bp.n_pop > 0.0 AND COALESCE(bc.n_decided, 0) = 0 LIMIT 1"
                )
                if con.execute(missing_sql).fetchone() is not None:
                    return []
            q_sql = _ht_truth_space_query_sql(pops_sql, fb_expr, band_expr, threshold_actual, tt_adj_expr)
            return cast("list[_Rec]", con.sql(q_sql).to_arrow_table().to_pylist())
        finally:
            drop_rel(con, "__fuse_ht_labels_with_predictions")


def compute_splink_pairwise_truth_space(con: _Con, scored_table: str, truth_table: str, uid_col: str, clean_truth_sql: str, **kw: Any) -> list[_Rec]:
    def _ns(col: str) -> str:
        return f"LOWER(regexp_replace(TRIM(CAST({col} AS VARCHAR)), '^(src_|norm_)', '', 'i'))"

    def _nuid(col_expr: str, src_expr: str) -> str:
        u_str = f"CAST({col_expr} AS VARCHAR)"
        pfx = f"({_ns(src_expr)} || ':')"
        return (
            f"CASE WHEN {src_expr} IS NULL OR TRIM(CAST({src_expr} AS VARCHAR)) = '' THEN {u_str} "
            f"WHEN STARTS_WITH(LOWER({u_str}), {pfx}) THEN ({pfx} || SUBSTR({u_str}, LENGTH({pfx}) + 1)) "
            f"WHEN STARTS_WITH(LOWER({u_str}), 'src_' || {pfx}) THEN ({pfx} || SUBSTR({u_str}, LENGTH({pfx}) + 5)) "
            f"WHEN STARTS_WITH(LOWER({u_str}), 'norm_' || {pfx}) THEN ({pfx} || SUBSTR({u_str}, LENGTH({pfx}) + 6)) "
            f"ELSE ({pfx} || {u_str}) END"
        )

    raw_lt = kw.get("link_type")
    link_type = normalize_link_mode(raw_lt, default="") if raw_lt is not None else ""
    if link_type == "link":
        link_type = "link_only"
    elif link_type == "dedupe":
        link_type = "dedupe_only"
    te, se, ue = map(escape_identifier, (truth_table, scored_table, uid_col))
    sc_map = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {se}").fetchall()}
    tc, sc = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {te}").fetchall()}, set(sc_map)
    su_l = next((sc_map[k] for k in (f"{uid_col.lower()}_l", "unique_id_l", "join_key_l") if k in sc_map), f"{uid_col}_l")
    su_r = next((sc_map[k] for k in (f"{uid_col.lower()}_r", "unique_id_r", "join_key_r") if k in sc_map), f"{uid_col}_r")
    sul_e, sur_e = f"s.{escape_identifier(su_l)}", f"s.{escape_identifier(su_r)}"
    if not bool(kw.get("single_dedupe")) and "source_dataset" in tc and "source_dataset_l" in sc and "source_dataset_r" in sc:
        ns, nsl, nsr = _ns("source_dataset"), _ns("s.source_dataset_l"), _ns("s.source_dataset_r")
        cnts = [int(r[0]) for r in con.execute(f"SELECT COUNT(*) FROM {te} GROUP BY {ns}").fetchall()]
        nt, multi = sum(cnts), len(cnts) > 1
        default_mode = ("link_and_dedupe" if con.execute(f"SELECT 1 FROM {se} s WHERE {nsl} = {nsr} LIMIT 1").fetchone() is not None else "link_only") if multi else "link_and_dedupe"
        mode = link_type or default_mode
        if mode == "link_and_dedupe":
            tl, pc, sn_where = max(1, (nt * (nt - 1)) // 2), "l.truth_cid = r.truth_cid AND (l.src < r.src OR (l.src = r.src AND l.uid < r.uid))", ""
        elif mode == "dedupe_only":
            tl, pc, sn_where = max(1, sum((c * (c - 1)) // 2 for c in cnts)), "l.truth_cid = r.truth_cid AND l.src = r.src AND l.uid < r.uid", f" WHERE {nsl} = {nsr}"
        else:
            tl, pc, sn_where = max(1, sum(cnts[i] * cnts[j] for i in range(len(cnts)) for j in range(i + 1, len(cnts)))), "l.truth_cid = r.truth_cid AND l.src < r.src", f" WHERE {nsl} != {nsr}"
        ssel, tu = f"{ns} AS src,", _nuid(ue, "source_dataset")
        sul, sur = _nuid(sul_e, "s.source_dataset_l"), _nuid(sur_e, "s.source_dataset_r")
    else:
        nt = int((con.execute(f"SELECT COUNT(*) FROM {te}").fetchone() or (0,))[0])
        tl, ssel, pc, sn_where = max(1, (nt * (nt - 1)) // 2), "", "l.truth_cid = r.truth_cid AND l.uid < r.uid", ""
        tu, sul, sur = f"CAST({ue} AS VARCHAR)", f"CAST({sul_e} AS VARCHAR)", f"CAST({sur_e} AS VARCHAR)"
    q = f"WITH tn AS (SELECT {ssel} {tu} AS uid, {clean_truth_sql} AS truth_cid FROM {te}), pp AS (SELECT LEAST(l.uid, r.uid) AS uid_l, GREATEST(l.uid, r.uid) AS uid_r FROM tn l JOIN tn r ON {pc} WHERE l.truth_cid IS NOT NULL), sn AS (SELECT LEAST({sul}, {sur}) AS uid_l, GREATEST({sul}, {sur}) AS uid_r, CAST(s.match_weight AS DOUBLE) AS match_weight, CASE WHEN tl.truth_cid IS NOT NULL AND tl.truth_cid = tr.truth_cid THEN 1.0::DOUBLE ELSE 0.0::DOUBLE END AS clerical_match_score FROM {se} s JOIN tn tl ON {sul} = tl.uid JOIN tn tr ON {sur} = tr.uid{sn_where}) SELECT clerical_match_score, TRUE AS found_by_blocking_rules, match_weight FROM sn UNION ALL SELECT 1.0::DOUBLE, FALSE, -999.0::DOUBLE FROM pp p WHERE NOT EXISTS (SELECT 1 FROM sn s WHERE s.uid_l = p.uid_l AND s.uid_r = p.uid_r)"
    return compute_splink_truth_space_from_scored(con, q, total_labels=tl)


def compute_splink_pairwise_truth_metrics(con: _Con, scored_table: str, truth_table: str, uid_col: str, clean_truth_sql: str, **kw: Any) -> dict[str, float]:
    recs = compute_splink_pairwise_truth_space(con, scored_table, truth_table, uid_col, clean_truth_sql, **kw)
    return extract_truth_space_metrics_at_threshold(recs, threshold_weight=kw.get("threshold_weight", 0.0))


def evaluate_thresholds_from_labels(linker: Linker, labels_table_name: str | None = None, **kw: Any) -> list[_Rec]:
    con, tbl, te, cnames, ecols, _, need_alias = _chk_lbls(linker, labels_table_name or kw.get("labels_table"))
    before, et, tmp, df = _c.splink_table_names(linker), tbl, None, None
    try:
        if "clerical_match_score" in cnames or need_alias:
            et = tmp = f"_fuse_eval_labels_{uuid.uuid4().hex[:8]}"
            where_sql = " WHERE clerical_match_score IS NOT NULL" if "clerical_match_score" in cnames else ""
            con.execute(f"CREATE OR REPLACE TEMP TABLE {escape_identifier(tmp)} AS SELECT {ecols} FROM {te}{where_sql}")
        ak: _Rec = {
            "threshold_match_probability": float(kw.get("threshold_match_probability", 0.5)),
            "match_weight_round_to_nearest": kw.get("match_weight_round_to_nearest", 0.1),
            "output_type": "table",
            "add_metrics": kw.get("add_metrics") or _EVAL_M,
        }
        df = cast("Any", linker.evaluation.accuracy_analysis_from_labels_table)(et, **ak)
        return cast("list[_Rec]", df.as_record_list())
    finally:
        _c.drop_sdfs(df)
        drop_rel(con, tmp)
        _c.drop_created_tables(con, linker, before)


def _linker_uid_is_integer(con: _Con, linker: Linker, uid_col: str) -> bool:
    uid_low = uid_col.lower()
    for sdf in (getattr(linker, "_input_tables_dict", None) or {}).values():
        pn = getattr(sdf, "physical_name", None)
        if not isinstance(pn, str) or not pn:
            continue
        with contextlib.suppress(Exception):
            for col_name, col_type, *_ in con.execute(f"DESCRIBE {escape_identifier(pn)}").fetchall():
                if str(col_name).lower() == uid_low:
                    return str(col_type).strip().upper() in _INT_SQL_TYPES
    return False


def _eval_label_alias_map(cnames: set[str], uid_col: str, src_col: Any) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    if uid_col.lower() != "unique_id" and f"{uid_col.lower()}_l" not in cnames and "unique_id_l" in cnames:
        alias_map["unique_id_l"] = f"{uid_col}_l"
        alias_map["unique_id_r"] = f"{uid_col}_r"
    if isinstance(src_col, str) and src_col.lower() != "source_dataset" and f"{src_col.lower()}_l" not in cnames and "source_dataset_l" in cnames:
        alias_map["source_dataset_l"] = f"{src_col}_l"
        alias_map["source_dataset_r"] = f"{src_col}_r"
    return alias_map


def _prepare_eval_labels_temp(linker: Linker, labels_table_name: str | None) -> tuple[_Con, str, str, int]:
    con, _tbl, te, cnames, _ecols, _cnt, _need_alias = _chk_lbls(linker, labels_table_name)
    so = getattr(linker, "_settings_obj", None)
    cis = getattr(so, "column_info_settings", None)
    uid_col = str(getattr(cis, "unique_id_column_name", None) or getattr(so, "unique_id_column_name", None) or "unique_id")
    src_col = getattr(cis, "source_dataset_column_name", None)
    is_int = _linker_uid_is_integer(con, linker, uid_col)
    alias_map = _eval_label_alias_map(cnames, uid_col, src_col)
    uid_targets = {f"{uid_col.lower()}_l", f"{uid_col.lower()}_r"}
    proj_parts: list[str] = []
    for row in con.execute(f"DESCRIBE {te}").fetchall():
        cn = str(row[0])
        out_cn = alias_map.get(cn.lower(), cn)
        qc = escape_identifier(cn)
        qout = escape_identifier(out_cn)
        cast_int = is_int and out_cn.lower() in uid_targets
        expr = f"TRY_CAST({qc} AS BIGINT)" if cast_int else qc
        proj_parts.append(f"{expr} AS {qout}" if expr != qout else qout)
    tmp_name = f"_fuse_eval_lbls_{uuid.uuid4().hex[:8]}"
    where_sql = " WHERE clerical_match_score IS NOT NULL" if "clerical_match_score" in cnames else ""
    con.execute(f"CREATE OR REPLACE TEMP TABLE {escape_identifier(tmp_name)} AS SELECT {', '.join(proj_parts)} FROM {te}{where_sql}")
    decided = int((con.execute(f"SELECT COUNT(*) FROM {escape_identifier(tmp_name)}").fetchone() or (0,))[0])
    return con, tmp_name, uid_col, decided


def _run_unfloored_labels_pipeline(linker: Linker, eval_table: str) -> _c.SplinkDataFrame:
    with SPLINK_BLOCKING_ANALYSIS_LOCK, _c.override_retain_columns(linker, retain_matching=True, retain_intermediate=False), _c.prior_only_prediction_guard(linker):
        pipe = _c.CTEPipeline()
        _c.enqueue_df_concat_with_tf(linker, pipe)
        pipe.enqueue_list_of_sqls(_c.predictions_from_sample_of_pairwise_labels_sql(linker, eval_table))
        return cast("_c.SplinkDataFrame", cast("Any", linker)._db_api.sql_pipeline_to_splink_dataframe(pipe))


def cutpoint_band_case_sql(weight_expr: str, cutpoints: Sequence[float]) -> str:
    cps = [float(c) for c in cutpoints]
    if not cps:
        return "0::INTEGER"
    branches = " ".join(f"WHEN {weight_expr} < {cp}::DOUBLE THEN {idx}::INTEGER" for idx, cp in enumerate(cps))
    return f"CASE {branches} ELSE {len(cps)}::INTEGER END"


def _build_holdout_band_join_sql(con: _Con, pred_tbl: str, lbl_tbl: str, uid_col: str, cutpoints: Sequence[float]) -> str:
    pe = escape_identifier(pred_tbl)
    le = escape_identifier(lbl_tbl)
    p_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {pe}").fetchall()}
    l_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {le}").fetchall()}
    pul = escape_identifier(p_cols.get(f"{uid_col.lower()}_l", "unique_id_l"))
    pur = escape_identifier(p_cols.get(f"{uid_col.lower()}_r", "unique_id_r"))
    p_has_src = "source_dataset_l" in p_cols and "source_dataset_r" in p_cols
    psl = f"COALESCE(CAST(p.{escape_identifier(p_cols['source_dataset_l'])} AS VARCHAR), '')" if p_has_src else "''"
    psr = f"COALESCE(CAST(p.{escape_identifier(p_cols['source_dataset_r'])} AS VARCHAR), '')" if p_has_src else "''"
    cp_case = cutpoint_band_case_sql("CAST(p.match_weight AS DOUBLE)", cutpoints)
    if "band_id" not in l_cols:
        return (
            f"SELECT CAST(p.{pul} AS VARCHAR) AS uid_l, CAST(p.{pur} AS VARCHAR) AS uid_r, {psl} AS src_l, {psr} AS src_r, "
            f"CAST(p.clerical_match_score AS DOUBLE) AS clerical_match_score, CAST(p.match_weight AS DOUBLE) AS match_weight, "
            f"CAST(p.found_by_blocking_rules AS BOOLEAN) AS found_by_blocking_rules, {cp_case} AS band_id FROM {pe} p"
        )
    lul = escape_identifier(l_cols.get(f"{uid_col.lower()}_l", "unique_id_l"))
    lur = escape_identifier(l_cols.get(f"{uid_col.lower()}_r", "unique_id_r"))
    has_src = p_has_src and "source_dataset_l" in l_cols and "source_dataset_r" in l_cols
    bsl = f"COALESCE(CAST(b.{escape_identifier(l_cols['source_dataset_l'])} AS VARCHAR), '')" if has_src else "''"
    bsr = f"COALESCE(CAST(b.{escape_identifier(l_cols['source_dataset_r'])} AS VARCHAR), '')" if has_src else "''"
    ps_cond = f" AND {psl} = bl.s_l AND {psr} = bl.s_r" if has_src else ""
    ps_grp = f", p.{escape_identifier(p_cols['source_dataset_l'])}, p.{escape_identifier(p_cols['source_dataset_r'])}" if p_has_src else ""
    return (
        f"WITH band_lookup AS ("
        f"SELECT CAST(b.{lul} AS VARCHAR) AS u_l, {bsl} AS s_l, CAST(b.{lur} AS VARCHAR) AS u_r, {bsr} AS s_r, CAST(b.band_id AS INTEGER) AS band_id FROM {le} b "
        f"UNION ALL "
        f"SELECT CAST(b.{lur} AS VARCHAR) AS u_l, {bsr} AS s_l, CAST(b.{lul} AS VARCHAR) AS u_r, {bsl} AS s_r, CAST(b.band_id AS INTEGER) AS band_id FROM {le} b"
        f") "
        f"SELECT CAST(p.{pul} AS VARCHAR) AS uid_l, CAST(p.{pur} AS VARCHAR) AS uid_r, {psl} AS src_l, {psr} AS src_r, "
        f"CAST(p.clerical_match_score AS DOUBLE) AS clerical_match_score, CAST(p.match_weight AS DOUBLE) AS match_weight, "
        f"CAST(p.found_by_blocking_rules AS BOOLEAN) AS found_by_blocking_rules, "
        f"CASE WHEN MAX(bl.band_id) IS NOT NULL AND MAX(bl.band_id) >= 0 THEN MAX(bl.band_id) ELSE {cp_case} END AS band_id "
        f"FROM {pe} p LEFT JOIN band_lookup bl ON CAST(p.{pul} AS VARCHAR) = bl.u_l AND CAST(p.{pur} AS VARCHAR) = bl.u_r{ps_cond} "
        f"GROUP BY p.{pul}, p.{pur}{ps_grp}, p.clerical_match_score, p.match_weight, p.found_by_blocking_rules"
    )


def score_holdout_labels_with_linker(linker: Linker, labels_table_name: str, *, cutpoints: Sequence[float] = (-4.0, 0.0, 4.0)) -> list[_Rec]:
    before = _c.splink_table_names(linker)
    con, tmp_tbl, uid_col, decided = _prepare_eval_labels_temp(linker, labels_table_name)
    sdf: _c.SplinkDataFrame | None = None
    try:
        if decided == 0:
            return []
        sdf = _run_unfloored_labels_pipeline(linker, tmp_tbl)
        join_sql = _build_holdout_band_join_sql(con, sdf.physical_name, tmp_tbl, uid_col, cutpoints)
        return cast("list[_Rec]", con.sql(join_sql).to_arrow_table().to_pylist())
    finally:
        _c.drop_sdfs(sdf)
        drop_rel(con, tmp_tbl)
        _c.drop_created_tables(con, linker, before)


def evaluate_holdout_with_linker(
    linker: Linker,
    labels_table_name: str,
    band_populations: Mapping[int, int | float] | Sequence[int | float],
    *,
    threshold_weight: float | None = 0.0,
    cutpoints: Sequence[float] = (-4.0, 0.0, 4.0),
    match_weight_round_to_nearest: float | None = None,
) -> tuple[list[_Rec], dict[str, float]]:
    before = _c.splink_table_names(linker)
    con, tmp_tbl, uid_col, decided = _prepare_eval_labels_temp(linker, labels_table_name)
    sdf: _c.SplinkDataFrame | None = None
    try:
        if decided == 0:
            return [], extract_truth_space_metrics_at_threshold([], threshold_weight=threshold_weight)
        sdf = _run_unfloored_labels_pipeline(linker, tmp_tbl)
        join_sql = _build_holdout_band_join_sql(con, sdf.physical_name, tmp_tbl, uid_col, cutpoints)
        recs = compute_horvitz_thompson_truth_space_from_scored(con, join_sql, band_populations, match_weight_round_to_nearest=match_weight_round_to_nearest)
        return recs, extract_truth_space_metrics_at_threshold(recs, threshold_weight=threshold_weight)
    finally:
        _c.drop_sdfs(sdf)
        drop_rel(con, tmp_tbl)
        _c.drop_created_tables(con, linker, before)


def normalize_splink_chart_spec(obj: Any) -> _Rec:
    if isinstance(obj, dict):
        spec = obj
    elif isinstance(cd := getattr(obj, "chart_dict", None), dict):
        spec = cd
    elif hasattr(obj, "to_dict"):
        spec = cast("_Rec", obj.to_dict())
    else:
        raise TypeError(f"Cannot convert {type(obj)} to dict")

    def _w(n: Any) -> Any:
        if isinstance(n, dict):
            return {
                k: (
                    _COLORS.get(v.lower(), v)
                    if k in ("color", "stroke", "fill", "value") and isinstance(v, str)
                    else ([_COLORS.get(i.lower(), i) if isinstance(i, str) else _w(i) for i in v] if k == "range" and isinstance(v, list) else _w(v))
                )
                for k, v in n.items()
            }
        return [_w(i) for i in n] if isinstance(n, list) else n

    return cast("_Rec", _w(spec))


def generate_model_charts(linker: Linker) -> _Rec:
    return {k: normalize_splink_chart_spec(getattr(linker.visualisations, k)()) for k in ("m_u_parameters_chart", "match_weights_chart", "parameter_estimate_comparisons_chart")}


def _collect_chart_cols(settings_dict: _Rec, uc: str) -> tuple[list[str], dict[str, list[str]]]:  # noqa: C901  # ponytail: split when next touched
    seen, scalars, structs = {uc.lower()}, list[str](), dict[str, list[str]]()

    def _add(raw: str) -> None:
        if (c := raw.strip()) and c.lower() not in seen:
            seen.add(c.lower())
            scalars.append(c)

    for c in (x for x in settings_dict.get("comparisons", ()) if isinstance(x, dict)):
        _add(str(c.get("output_column_name") or c.get("column_name") or c.get("col_name") or ""))
        for lv in c.get("comparison_levels", ()):
            if isinstance(lv, dict) and lv.get("sql_condition"):
                with contextlib.suppress(Exception):
                    for cn in sqlglot.parse_one(str(lv["sql_condition"]), read="duckdb").find_all(exp.Column):
                        tn, nm = cn.table.strip(), cn.name.strip()
                        if tn.lower().endswith(("_l", "_r")) and (base := tn[:-2].strip()) and nm:
                            _add(base)
                            flds = structs.setdefault(base.lower(), [])
                            if nm.lower() not in {f.lower() for f in flds}:
                                flds.append(nm)
                        elif not tn.lower().endswith(("_l", "_r")):
                            _add(nm[:-2] if nm.lower().endswith(("_l", "_r")) else nm)
    for d in ("first_name", "surname", "dob") if not scalars else ():
        _add(d)
    return scalars, structs


def generate_charts_for_settings(settings_dict: _Rec, temp_dir: Any = None) -> _Rec:
    uc = str(settings_dict.get("unique_id_column_name") or "unique_id")
    scalars, structs = _collect_chart_cols(settings_dict, uc)
    cols = [f"{escape_identifier(uc)} INT", *(f"{escape_identifier(s)} STRUCT({sf})" if (sf := ", ".join(f"{escape_identifier(f)} VARCHAR" for f in structs.get(s.lower(), ()))) else f"{escape_identifier(s)} VARCHAR" for s in scalars)]
    con = duckdb.connect(":memory:")
    try:
        vs = ", ".join(["1"] + ["NULL" if " STRUCT(" in c else "'a'" for c in cols[1:]])
        con.execute(f'CREATE TABLE "_dummy" ({", ".join(cols)}); INSERT INTO "_dummy" VALUES ({vs});')
        return generate_model_charts(create_splink_linker(con, "_dummy", settings_dict, temp_dir, validate_settings=False))
    finally:
        con.close()


def generate_unlinkables_chart(linker: Linker, x_col: Literal["match_weight", "match_probability"] = "match_weight", **kw: Any) -> _Rec:
    max_rows, seed, con = int(kw.get("max_rows", 50_000)), int(kw.get("seed", 42)), _c.get_linker_duckdb_con(linker)
    idfs, cnts = (getattr(linker, "_input_tables_dict", None) or {}), dict[str, int]()
    samp_tables: list[str] = []
    slnk = None
    before = _c.splink_table_names(linker)
    try:
        if con is not None:
            with contextlib.suppress(Exception):
                for nm, sdf in idfs.items():
                    cnts[nm] = int((con.execute(f"SELECT COUNT(*) FROM {escape_identifier(sdf.physical_name)}").fetchone() or (0,))[0])
        if (tot := sum(cnts.values())) > max_rows and con is not None:
            samp: dict[str, str] = {}
            for nm, sdf in idfs.items():
                pq, ns = escape_identifier(sdf.physical_name), max(1, round(max_rows * cnts.get(nm, 0) / tot))
                csql = ", ".join(escape_identifier(str(r[0])) for r in con.execute(f"DESCRIBE {pq}").fetchall())
                tmp_tbl = f"_fuse_unlink_samp_{uuid.uuid4().hex}"
                con.execute(f"CREATE TEMP TABLE {escape_identifier(tmp_tbl)} AS SELECT {csql} FROM {pq} USING SAMPLE reservoir({ns} ROWS) REPEATABLE ({seed})")
                samp_tables.append(tmp_tbl)
                samp[nm] = tmp_tbl
            so = getattr(linker, "_settings_obj", None)
            slnk = create_splink_linker(con, samp, dict(so.as_dict()) if so is not None and hasattr(so, "as_dict") else {}, validate_settings=False)
            return normalize_splink_chart_spec(slnk.evaluation.unlinkables_chart(x_col=x_col))
        return normalize_splink_chart_spec(linker.evaluation.unlinkables_chart(x_col=x_col))
    finally:
        if con is not None:
            for t in samp_tables:
                drop_rel(con, t)
            if slnk is not None:
                _c.drop_sdfs(*(getattr(slnk, "_input_tables_dict", None) or {}).values(), force=True)
            _c.drop_created_tables(con, linker, before)
            _c.drop_created_tables(con, slnk)


def generate_tf_adjustment_chart(linker: Linker, column: str, n_most_freq: int = 10, n_least_freq: int = 10) -> _Rec:
    return normalize_splink_chart_spec(linker.visualisations.tf_adjustment_chart(column, n_most_freq=n_most_freq, n_least_freq=n_least_freq))


def build_splink_accuracy_chart_from_records(recs: list[_Rec], output_type: str) -> _Rec:
    if output_type in ("precision_recall", "roc"):
        return normalize_splink_chart_spec((_c.PrecisionRecallChart if output_type == "precision_recall" else _c.ROCChart)(recs))
    return normalize_splink_chart_spec((_c.AccuracyChart if output_type == "accuracy" else _c.ThresholdSelectionToolChart)(recs, add_metrics=_EVAL_M))


def generate_splink_accuracy_chart_from_scored(con: _Con, labels_with_predictions_sql: str, output_type: str, **kw: Any) -> _Rec:
    recs = compute_splink_truth_space_from_scored(con, labels_with_predictions_sql, total_labels=kw.get("total_labels"))
    return build_splink_accuracy_chart_from_records(recs, output_type)


def _strip_internal_row_col(cols: list[tuple[str, str]]) -> list[tuple[str, str]]:
    filtered = [c for c in cols if c[0].lower() != "__row"]
    return filtered or cols


def _aligned_completeness_tables(raw: Any, table_names: Sequence[str], tok: str, temp_views: list[str]) -> list[str]:
    descs = [_strip_internal_row_col(_describe_cols_types(raw, t)) for t in table_names]
    if len(table_names) == 1:
        if len(descs[0]) == len(_describe_cols_types(raw, table_names[0])):
            return list(table_names)
        vn = f"_fuse_comp_v0_{tok}"
        cols_sql = ", ".join(escape_identifier(c) for c, _ in descs[0])
        raw.execute(f"CREATE TEMP VIEW {escape_identifier(vn)} AS SELECT {cols_sql} FROM {escape_identifier(table_names[0])}")
        temp_views.append(vn)
        return [vn]
    keys = [f"t{i}" for i in range(len(table_names))]
    t_desc = dict(zip(keys, descs, strict=True))
    union_cols = widened_union_cols(raw, keys, t_desc, skip_col_low="source_dataset") or widened_union_cols(raw, keys, t_desc)
    aligned: list[str] = []
    for i, (k, tbl) in enumerate(zip(keys, table_names, strict=True)):
        vn = f"_fuse_comp_v{i}_{tok}"
        proj = ", ".join(union_proj_exprs(union_cols, t_desc[k]))
        raw.execute(f"CREATE TEMP VIEW {escape_identifier(vn)} AS SELECT {proj} FROM {escape_identifier(tbl)}")
        temp_views.append(vn)
        aligned.append(vn)
    return aligned


def generate_splink_completeness_chart(con: _Con, table_names: Sequence[str], display_names: Sequence[str] | None = None) -> _Rec:
    if not table_names:
        raise ValueError("At least one table name is required for completeness chart.")
    raw, tok = getattr(con, "_raw", con), uuid.uuid4().hex[:8]
    raw_names = list(display_names) if display_names else list(table_names)
    if len(raw_names) != len(table_names):
        raise ValueError("display_names must match table_names length.")
    chart_names = [n.replace("'", "''") for n in raw_names]
    api = DuckDBAPI(connection=raw)
    temp_views: list[str] = []
    sdfs: list[Any] = []
    try:
        aligned_tables = _aligned_completeness_tables(raw, table_names, tok, temp_views)
        sdfs = [api.register(raw.table(t), table_name=f"_fuse_comp_{i}_{tok}") for i, t in enumerate(aligned_tables)]
        return normalize_splink_chart_spec(splink_exploratory.completeness_chart(sdfs, table_names_for_chart=chart_names))
    finally:
        _c.drop_sdfs(*sdfs, force=True)
        _c.drop_created_tables(raw, api)
        drop_temp_views(raw, temp_views)


def _validate_scalar_col_ast(raw_col: str, col_map: Mapping[str, str]) -> ColumnExpression:
    if PROHIBITED_FILE_FUNC_PATTERN.search(raw_col):
        raise ValueError("Prohibited SQL function in column expression.")
    validate_where_clause(raw_col)
    ast = sqlglot.parse_one(raw_col, read="duckdb")
    if any(isinstance(n, (exp.Query, exp.AggFunc, exp.Window)) for n in ast.walk()):
        raise ValueError("Profile column expression must be a scalar expression without subqueries, aggregates, or windows.")
    cols = list(ast.find_all(exp.Column))
    if not cols or any(col.table or col.name.lower() not in col_map for col in cols):
        raise ValueError("Profile column expression must reference valid unqualified columns of the source table.")
    sql_expr = ast.sql(dialect="duckdb")
    if not re.search(r"\([^)]*\)", sql_expr) and "||" not in sql_expr:
        sql_expr = f"({sql_expr})"
    return ColumnExpression(sql_expr)


def _resolve_profile_column_expr(tbl_cols: Sequence[str], column: str) -> str | ColumnExpression:
    if not (raw_col := column.strip()):
        raise ValueError("Column or expression cannot be empty.")
    col_map = {c.lower(): c for c in tbl_cols}
    unquoted = unquote_identifier(raw_col)
    if (actual := col_map.get(raw_col.lower()) or col_map.get(unquoted.lower())) is not None:
        return escape_identifier(actual)
    return _validate_scalar_col_ast(raw_col, col_map)


def _profile_sample_cols(tbl_cols: Sequence[str], target_expr: str | ColumnExpression) -> list[str]:
    col_map = {c.lower(): c for c in tbl_cols}
    expr_sql = target_expr if isinstance(target_expr, str) else target_expr.raw_sql_expression
    with contextlib.suppress(Exception):
        ast = sqlglot.parse_one(expr_sql, read="duckdb")
        seen: set[str] = set()
        proj: list[str] = []
        for col in ast.find_all(exp.Column):
            if (actual := col_map.get(col.name.lower())) is not None and actual.lower() not in seen:
                seen.add(actual.lower())
                proj.append(actual)
        if proj:
            return proj
    return list(tbl_cols)


def generate_splink_profile_column_chart(con: _Con, table_name: str, column: str, *, seed: int = 42, max_rows: int = 100_000, top_n: int = 10, bottom_n: int = 10, row_count: int | None = None) -> _Rec:
    raw, tok = getattr(con, "_raw", con), uuid.uuid4().hex[:8]
    esc_tbl = escape_identifier(table_name)
    tbl_cols = [str(r[0]) for r in raw.execute(f"DESCRIBE {esc_tbl}").fetchall()]
    target_expr = _resolve_profile_column_expr(tbl_cols, column)
    total_rows = int(row_count) if row_count is not None else int((raw.execute(f"SELECT COUNT(*) FROM {esc_tbl}").fetchone() or (0,))[0] or 0)
    if total_rows <= 0:
        raise ValueError(f"Source table '{table_name}' is empty.")
    tmp_tbl: str | None = None
    src_tbl = table_name
    api = DuckDBAPI(connection=raw)
    sdf: Any = None
    try:
        if total_rows > max_rows:
            tmp_tbl = f"_fuse_prof_samp_{tok}"
            csql = ", ".join(escape_identifier(c) for c in _profile_sample_cols(tbl_cols, target_expr))
            raw.execute(f"CREATE TEMP TABLE {escape_identifier(tmp_tbl)} AS SELECT {csql} FROM {esc_tbl} USING SAMPLE reservoir({int(max_rows)} ROWS) REPEATABLE ({int(seed)})")
            src_tbl = tmp_tbl
        sdf = api.register(raw.table(src_tbl), table_name=f"_fuse_prof_{tok}")
        return normalize_splink_chart_spec(splink_exploratory.profile_columns(sdf, column_expressions=[target_expr], top_n=top_n, bottom_n=bottom_n))
    except _c.SplinkException as e:
        msg = str(e)
        if "No non-null column expressions" in msg:
            return {}
        summary = msg.split("Error was:", 1)[1].split("\n\nLINE ", 1)[0].strip() if "Error was:" in msg else msg.splitlines()[0]
        raise ValueError(summary or "Column expression evaluation failed.") from e
    finally:
        _c.drop_sdfs(sdf, force=True)
        _c.drop_created_tables(raw, api)
        if tmp_tbl is not None:
            drop_rel(raw, tmp_tbl)


def generate_splink_match_weights_histogram(con: _Con, scored_sql: str) -> _Rec:
    rs, mwh = scored_sql.strip(), f"_fused_mwh_pred_{uuid.uuid4().hex[:8]}"
    te, mq, sdf = escape_identifier(unquote_identifier(rs)), escape_identifier(mwh), None
    sq = rs if rs.lower().startswith(("select", "with")) else f"SELECT match_weight FROM {te}"
    con.execute(f"CREATE OR REPLACE TEMP VIEW {mq} AS WITH src AS ({sq}) SELECT CAST(match_weight AS DOUBLE) AS match_weight FROM src WHERE match_weight IS NOT NULL")
    lnk = None
    try:
        if con.execute(f"SELECT 1 FROM {mq} LIMIT 1").fetchone() is None:
            raise ValueError("Scored pairs contain zero non-null match weights.")
        raw = getattr(con, "_raw", con)
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            lnk = create_splink_linker(con, {"_mwh": raw.sql("SELECT 1 AS unique_id_l")}, {"link_type": "dedupe_only", "unique_id_column_name": "unique_id_l", "comparisons": []}, temp_dir=None, validate_settings=False)
            sdf = cast("_c.SplinkDataFrame", cast("Any", lnk)._table_to_splink_dataframe("__splink__df_predict", mwh))
            return normalize_splink_chart_spec(lnk.visualisations.match_weights_histogram(sdf))
    finally:
        _c.drop_sdfs(sdf)
        if lnk is not None:
            _c.drop_sdfs(*(getattr(lnk, "_input_tables_dict", None) or {}).values(), force=True)
        drop_rel(con, mwh)
        _c.drop_created_tables(con, lnk)
