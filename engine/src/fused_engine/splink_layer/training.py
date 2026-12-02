"""Splink Layer Training, Blocking Analysis, Prior Estimation, Truth Evaluation & Charts."""

from __future__ import annotations

import contextlib
import logging
import math
import re
import threading
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, cast

import duckdb
import splink.blocking_analysis as ba
import splink.exploratory as splink_exploratory
import sqlglot
from splink import ColumnExpression, DuckDBAPI
from sqlglot import exp

from fused_engine.sqlutil import PROHIBITED_FILE_FUNC_PATTERN, drop_rel, escape_identifier, normalize_link_mode, resolve_unique_id_col, unquote_identifier, validate_arrays_to_explode, validate_where_clause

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
DEFAULT_U_ALPHA_0: float = 200.0
MIN_U_ALPHA_0: float = 20.0
DEFAULT_U_MIN_NEFF: float = 20.0
IPW_WEIGHT_MIN: float = 0.05
IPW_WEIGHT_MAX: float = 10.0
_QUEUE_SOURCE_PROPENSITY: dict[str, float] = {"random": 1.0, "stratified": 1.0, "uncertain": 3.5, "suspicious": 5.0, "bridge": 5.0}
_COLORS = {"red": "#D55E00", "green": "#0072B2", "black": "#e2e8f0", "grey": "#94a3b8", "gray": "#94a3b8"}
_ID_SKIP = {"unique_id", "id", "cluster_id", "source_dataset", "source", "created_at", "updated_at"}
_EVAL_M = ["f1", "accuracy", "specificity", "npv"]
_INT_SQL_TYPES = frozenset({"TINYINT", "SMALLINT", "INTEGER", "INT", "INT1", "INT2", "INT4", "INT8", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT", "INT128", "UINT128"})


def _describe_cols_types(con: _Con, target: Any) -> list[tuple[str, str]]:
    if isinstance(target, str):
        return [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {escape_identifier(target)}").fetchall()]
    return [(str(c), str(t)) for c, t in zip(target.columns, target.types, strict=True)]


def _project_union_targets(
    con: _Con, it_map: Mapping[str, Any], t_desc: Mapping[str, list[tuple[str, str]]], *, synth_uid: bool, skip_src_cols: frozenset[str] = frozenset({"source_dataset"})
) -> tuple[dict[str, duckdb.DuckDBPyRelation], dict[str, tuple[str, str]]]:
    base_skip: frozenset[str] = frozenset({"__fuse_uid"}) if synth_uid else frozenset()
    union_cols = widened_union_cols(con, list(it_map), t_desc, skip_col_low=skip_src_cols | base_skip) or widened_union_cols(con, list(it_map), t_desc, skip_col_low=base_skip or None)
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


def _n_largest_blocks_multi_link(raw: Any, queries: Sequence[str], engine_sql: str, n_largest: int, arrays_to_explode: Any) -> list[tuple[str, int]]:
    br = create_custom_blocking_rule(engine_sql, arrays_to_explode=arrays_to_explode).get_blocking_rule("duckdb")
    ejc = list(getattr(br, "_equi_join_conditions", None) or ())
    if not ejc:
        return []
    arr_cols = validate_arrays_to_explode(arrays_to_explode) or []
    src_ctes: list[str] = []
    for idx, q in enumerate(queries):
        base_q = f"({q})"
        if arr_cols:
            repl = ", ".join(f"unnest({escape_identifier(c)}) AS {escape_identifier(c)}" for c in arr_cols)
            base_q = f"(SELECT * REPLACE ({repl}) FROM {base_q})"
        key_exprs = [f"({l_expr if idx == 0 else r_expr}) AS key_{k}" for k, (l_expr, r_expr) in enumerate(ejc)]
        key_names = ", ".join(f"key_{k}" for k in range(len(ejc)))
        not_null = " AND ".join(f"key_{k} IS NOT NULL" for k in range(len(ejc)))
        src_ctes.append(f"SELECT {idx} AS __src_idx, {key_names}, COUNT(*)::HUGEINT AS c FROM (SELECT {', '.join(key_exprs)} FROM {base_q}) WHERE {not_null} GROUP BY {key_names}")
    key_names = ", ".join(f"key_{k}" for k in range(len(ejc)))
    agg_sql = (
        f"WITH per_src AS ({' UNION ALL '.join(src_ctes)}) "
        f"SELECT {key_names}, CAST(SUM(c) AS BIGINT) AS total_c "
        f"FROM per_src GROUP BY {key_names} HAVING COUNT(*) >= 2 "
        f"ORDER BY ((SUM(c) * SUM(c) - SUM(c * c)) // 2) DESC, total_c DESC LIMIT {int(n_largest)}"
    )
    rows = raw.execute(agg_sql).fetchall()
    out: list[tuple[str, int]] = []
    for row in rows:
        ks = " - ".join(str(v) for v in row[: len(ejc)])
        if ks not in ("None", "NULL", "null", ""):
            out.append((ks, int(row[len(ejc)])))
    return out


def compute_splink_n_largest_blocks(con: object, table_name: str | Sequence[str], engine_sql: str, where_valid: str, n_keys: int, **kw: Any) -> list[tuple[str, int]]:
    raw: Any = getattr(con, "_raw", con)
    api = DuckDBAPI(connection=raw)
    n_largest = int(kw.get("n_largest", 10))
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
    if lt in ("link", "link_only") and len(tbls) >= 3:
        return _n_largest_blocks_multi_link(raw, queries, engine_sql, n_largest, kw.get("arrays_to_explode"))
    two_link = lt in ("link", "link_only") and len(tbls) == 2
    tok = uuid.uuid4().hex[:8]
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


def _is_finite_num(val: Any) -> TypeGuard[int | float]:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _clamp(val: float) -> float:
    if not _is_finite_num(val):
        raise ValueError(f"Probability must be a finite float, got {val!r}")
    return max(PROB_EPSILON, min(1.0 - PROB_EPSILON, float(val)))


def _raw_level_prob(lv: Any, kind: Literal["m", "u"] = "m") -> Any:
    raw = getattr(lv, f"_{kind}_probability", None)
    if raw is not None:
        return raw
    key = f"{kind}_probability"
    if isinstance(d := getattr(lv, "_comparison_level_dict", None), Mapping) and key in d:
        return d[key]
    return _c.safe_level_probabilities(lv, raw=False)[0 if kind == "m" else 1]


def _parse_fixed_values(fixed_lvs: Sequence[Any], total_levels: int, cname: str, kind: Literal["m", "u"] = "m") -> list[tuple[Any, float]]:
    hi = (1.0 - PROB_EPSILON) if total_levels >= 2 else (1.0 + 1e-9)
    out: list[tuple[Any, float]] = []
    for lv in fixed_lvs:
        val = _raw_level_prob(lv, kind)
        if not _is_finite_num(val) or not (PROB_EPSILON <= float(val) <= hi):
            raise ValueError(f"Fixed {kind} probabilities for comparison '{cname}' must be finite numbers in [{PROB_EPSILON}, {1.0 - PROB_EPSILON}].")
        out.append((lv, float(val)))
    return out


def _validate_fixed_levels(nn: Sequence[Any], cname: str, kind: Literal["m", "u"] = "m") -> tuple[list[tuple[Any, float]], list[Any], float]:
    fix_attr = f"_fix_{kind}_probability"
    fixed_lvs = [lv for lv in nn if getattr(lv, fix_attr, False)]
    unfixed = [lv for lv in nn if not getattr(lv, fix_attr, False)]
    if not fixed_lvs:
        return [], unfixed, 0.0
    fixed = _parse_fixed_values(fixed_lvs, len(nn), cname, kind)
    mass = sum(p for _, p in fixed)
    if mass > 1.0 + 1e-9:
        raise ValueError(f"Fixed {kind} probabilities for comparison '{cname}' sum to {mass:.6f}, exceeding 1.0.")
    if not unfixed and abs(mass - 1.0) > 1e-9:
        raise ValueError(f"Fixed {kind} probabilities for comparison '{cname}' cover all levels and must sum to 1.0 (got {mass:.6f}).")
    if unfixed and mass > 1.0 - len(unfixed) * PROB_EPSILON + 1e-12:
        raise ValueError(f"Fixed {kind} probabilities for comparison '{cname}' leave insufficient residual mass for {len(unfixed)} unfixed level(s).")
    return fixed, unfixed, mass


def _waterfill_simplex(w: list[float], rem: float, floor: float) -> list[float]:
    out = [0.0] * len(w)
    active = list(range(len(w)))
    while active:
        w_sum = sum(w[i] for i in active)
        cand = {i: (rem / len(active) if w_sum <= 0.0 else rem * w[i] / w_sum) for i in active}
        low = {i for i in active if cand[i] < floor}
        if not low:
            for i in active:
                out[i] = cand[i]
            break
        for i in low:
            out[i] = floor
        rem -= floor * len(low)
        active = [i for i in active if i not in low]
    return out


def _project_bounded_simplex(weights: Sequence[float], total_mass: float, floor: float = PROB_EPSILON) -> list[float]:
    k = len(weights)
    if k == 0:
        return []
    if k == 1:
        return [_clamp(total_mass)]
    if total_mass <= k * floor:
        return [floor] * k
    w = [max(0.0, float(x)) if _is_finite_num(x) else 0.0 for x in weights]
    return _waterfill_simplex(w, float(total_mass), floor)


def _clamp_level_u(lv: Any) -> None:
    raw_u = getattr(lv, "_u_probability", None)
    _, u = _c.safe_level_probabilities(lv)
    if u is not None and _is_finite_num(u) and (raw_u is None or _is_finite_num(raw_u)):
        _c.set_level_probability(lv, "u", _clamp(u))


def _unfixed_clamp_m(lv: Any) -> float | None:
    raw = _raw_level_prob(lv, "m")
    if _is_finite_num(raw):
        return float(raw)
    if isinstance(raw, str):
        m_val = _c.safe_level_probabilities(lv, raw=False)[0]
        if _is_finite_num(m_val):
            return float(m_val)
    return None


def _clamp_comparison_levels(comp: Any) -> None:
    levels = list(getattr(comp, "comparison_levels", ()))
    for lv in levels:
        _clamp_level_u(lv)
    nn = [lv for lv in levels if not getattr(lv, "is_null_level", False)]
    if any(getattr(lv, "_fix_m_probability", False) for lv in nn):
        _, unfixed, fixed_mass = _validate_fixed_levels(nn, str(getattr(comp, "output_column_name", None) or ""), "m")
        m_vals = [_unfixed_clamp_m(lv) for lv in unfixed]
        if unfixed and all(v is not None for v in m_vals):
            projected = _project_bounded_simplex([v for v in m_vals if v is not None], max(len(unfixed) * PROB_EPSILON, 1.0 - fixed_mass))
            for lv, prob in zip(unfixed, projected, strict=True):
                _c.set_level_probability(lv, "m", prob)
        return
    for lv in levels:
        raw_m = getattr(lv, "_m_probability", None)
        m, _ = _c.safe_level_probabilities(lv)
        if m is not None and _is_finite_num(m) and (raw_m is None or _is_finite_num(raw_m)):
            _c.set_level_probability(lv, "m", _clamp(m))


def clamp_linker_probabilities(linker: Linker) -> None:
    so = getattr(linker, "_settings_obj", None)
    if so is not None and _is_finite_num(rp := getattr(so, "_probability_two_random_records_match", None)):
        so._probability_two_random_records_match = max(1e-9, min(1.0 - 1e-9, float(rp)))
    for comp in getattr(so, "comparisons", None) or ():
        _clamp_comparison_levels(comp)


def probe_em_rule_pair_count(linker: Any, blocking_rule: _Rule, record_sample_proportion: float) -> float | None:
    """Estimate total blocked pairs for a single EM rule so explicit record_sample_proportion < 1.0 downsamples in Splink 5."""
    con = _c.get_linker_duckdb_con(linker)
    idfs = list((getattr(linker, "_input_tables_dict", None) or {}).values())
    if con is None or not idfs:
        return None
    so = getattr(linker, "_settings_obj", None)
    cis = getattr(so, "column_info_settings", None)
    lt = str(getattr(so, "_link_type", None) or "dedupe_only")
    uid_col = str(getattr(cis, "unique_id_column_name", None) or getattr(so, "_unique_id_column_name", None) or "unique_id")
    src_col = getattr(cis, "source_dataset_column_name", None)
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


def _snapshot_level_priors(nn_list: Sequence[Sequence[Any]], kind: Literal["m", "u"] = "m") -> tuple[list[_SavedLevelPrior], list[list[float | None]]]:
    saved: list[_SavedLevelPrior] = []
    priors: list[list[float | None]] = []
    p_key = f"{kind}_probability"
    raw_attr = f"_{kind}_probability"
    tr_attr = f"_trained_{kind}_probabilities"
    p_idx = 0 if kind == "m" else 1
    for nn in nn_list:
        comp_priors: list[float | None] = []
        for lv in nn:
            dict_p = (getattr(lv, "_comparison_level_dict", None) or {}).get(p_key)
            trained_p = list(getattr(lv, tr_attr, None) or ())
            saved.append((lv, getattr(lv, raw_attr, None), dict_p, trained_p))
            comp_priors.append(_c.safe_level_probabilities(lv, raw=False)[p_idx])
        priors.append(comp_priors)
    return saved, priors


def _restore_level_priors(saved_priors: Sequence[_SavedLevelPrior], kind: Literal["m", "u"] = "m") -> None:
    p_key = f"{kind}_probability"
    raw_attr = f"_{kind}_probability"
    tr_attr = f"_trained_{kind}_probabilities"
    for lv, raw_p, dict_p, trained_p in saved_priors:
        setattr(lv, raw_attr, raw_p)
        setattr(lv, tr_attr, trained_p)
        if isinstance(d := getattr(lv, "_comparison_level_dict", None), dict):
            if dict_p is not None:
                d[p_key] = dict_p
            else:
                d.pop(p_key, None)


def _shrink_level_m(c_k: float, n_c: float, reg: float, alpha_0: float) -> float:
    if n_c <= 0.0:
        return reg
    if alpha_0 <= 0.0:
        return c_k / n_c
    return (c_k + alpha_0 * reg) / (n_c + alpha_0)


def _shrink_comparison_m(comp: Any, nn: Sequence[Any], pr: Sequence[float | None], *, has_mu: bool, level_counts: Mapping[tuple[str, int], float], comp_counts: Mapping[str, float], pos_cnt: int, alpha_0: float) -> None:
    cname = str(getattr(comp, "output_column_name", None) or "")
    n_c = comp_counts.get(cname, 0.0) if has_mu else float(pos_cnt)
    _, unfixed_lvs, sum_fixed = _validate_fixed_levels(nn, cname, "m")
    if not unfixed_lvs:
        return
    unfixed = [(lv, pv) for lv, pv in zip(nn, pr, strict=True) if not getattr(lv, "_fix_m_probability", False)]
    residual_mass = max(len(unfixed) * PROB_EPSILON, 1.0 - sum_fixed)
    raw_regs = [float(pv) if pv is not None and _is_finite_num(pv) and pv > 0.0 else (1.0 / len(unfixed)) for _, pv in unfixed]
    reg_sum = sum(raw_regs)
    norm_regs = [r / reg_sum for r in raw_regs] if reg_sum > 0.0 else [1.0 / len(unfixed)] * len(unfixed)
    counts = [0.0] * len(unfixed) if n_c <= 0.0 else [level_counts.get((cname, int(getattr(lv, "comparison_vector_value", -1))), 0.0) if has_mu else n_c * float(_c.safe_level_probabilities(lv, raw=True)[0] or 0.0) for lv, _ in unfixed]
    n_unfixed = sum(counts)
    raw_post = [_shrink_level_m(c_k, n_unfixed, nreg, alpha_0) for c_k, nreg in zip(counts, norm_regs, strict=True)]
    projected = _project_bounded_simplex(raw_post, residual_mass)
    for (lv, _), prob in zip(unfixed, projected, strict=True):
        _c.set_level_probability(lv, "m", prob)
        lv._trained_m_probabilities = [{"probability": prob, "description": "estimate m from pairwise labels", "m_or_u": "m"}]


def _apply_dirichlet_m_shrinkage(
    comps: Sequence[Any], nn_list: Sequence[Sequence[Any]], priors: Sequence[Sequence[float | None]], *, has_mu: bool, level_counts: Mapping[tuple[str, int], float], comp_counts: Mapping[str, float], pos_cnt: int, alpha_0: float
) -> None:
    for comp, nn, pr in zip(comps, nn_list, priors, strict=True):
        _shrink_comparison_m(comp, nn, pr, has_mu=has_mu, level_counts=level_counts, comp_counts=comp_counts, pos_cnt=pos_cnt, alpha_0=alpha_0)


def estimate_m_from_pairwise_labels(linker: Linker, labels_table_name: str | None = None, **kw: Any) -> None:
    alpha_0 = float(kw.get("alpha_0", 20.0))
    con, tbl, te, cnames, ecols, pos_cnt, need_alias = _chk_lbls(linker, labels_table_name or kw.get("labels_table"))
    before = _c.splink_table_names(linker)
    pos_tbl: str | None = None
    comps = list(getattr(getattr(linker, "_settings_obj", None), "comparisons", None) or ())
    try:
        tgt, pos_tbl, pos_cnt = _prepare_positive_labels_target(con, tbl, te, cnames, ecols, pos_cnt, need_alias)
        nn_list = [[lv for lv in getattr(c, "comparison_levels", ()) if not getattr(lv, "is_null_level", False)] for c in comps]
        saved_priors, priors = _snapshot_level_priors(nn_list, "m")
        for comp, nn in zip(comps, nn_list, strict=True):
            _validate_fixed_levels(nn, str(getattr(comp, "output_column_name", None) or ""), "m")
        try:
            cast("Any", linker.training).estimate_m_from_pairwise_labels(tgt)
            has_mu, level_counts, comp_counts = _read_mu_nonnull_counts(con, linker, before)
            if pos_cnt > 0:
                _apply_dirichlet_m_shrinkage(comps, nn_list, priors, has_mu=has_mu, level_counts=level_counts, comp_counts=comp_counts, pos_cnt=pos_cnt, alpha_0=alpha_0)
            clamp_linker_probabilities(linker)
        except Exception:
            _restore_level_priors(saved_priors, "m")
            raise
    finally:
        drop_rel(con, pos_tbl)
        _c.drop_created_tables(con, linker, before)


def _score_band_propensity(match_weight: float | None) -> float:
    if match_weight is None or not _is_finite_num(match_weight):
        return 1.0
    mw = float(match_weight)
    if mw < -4.0:
        return 1.0
    if mw < 0.0:
        return 2.0
    return 4.0 if mw < 4.0 else 10.0


def compute_ipw_weight(queue_source: str | None = None, match_weight: float | None = None, *, propensity: float | None = None, w_min: float = IPW_WEIGHT_MIN, w_max: float = IPW_WEIGHT_MAX) -> float:
    """Compute winsorized inverse-propensity weight correcting active-learning and score-stratum bias."""
    if not _is_finite_num(w_min) or not _is_finite_num(w_max) or float(w_min) <= 0.0 or float(w_min) > float(w_max):
        raise ValueError(f"Weight bounds must satisfy 0 < w_min <= w_max, got [{w_min!r}, {w_max!r}].")
    if propensity is not None and _is_finite_num(propensity) and float(propensity) > 0.0:
        raw = 1.0 / float(propensity)
    else:
        qs = str(queue_source).strip().lower() if queue_source is not None else ""
        q_prop = _QUEUE_SOURCE_PROPENSITY.get(qs, 1.0)
        raw = 1.0 / (q_prop * _score_band_propensity(match_weight))
    return max(float(w_min), min(float(w_max), raw))


def compute_kish_neff(weights: Sequence[float]) -> float:
    """Compute Kish effective sample size (sum w_i)^2 / sum(w_i^2) over positive finite weights."""
    valid = [float(w) for w in weights if _is_finite_num(w) and float(w) > 0.0]
    if not valid:
        return 0.0
    m = max(valid)
    scaled = [w / m for w in valid]
    s1 = sum(scaled)
    s2 = sum(x * x for x in scaled)
    return (s1 * s1) / s2 if s2 > 0.0 else 0.0


def _validate_u_learning_params(alpha_0_u: float, min_n_eff: float, w_min: float, w_max: float) -> tuple[float, float, float, float]:
    if not _is_finite_num(alpha_0_u) or float(alpha_0_u) < MIN_U_ALPHA_0:
        raise ValueError(f"alpha_0_u must be a finite number >= {MIN_U_ALPHA_0}, got {alpha_0_u!r}.")
    if not _is_finite_num(min_n_eff) or float(min_n_eff) <= 0.0:
        raise ValueError(f"min_n_eff must be a finite number > 0, got {min_n_eff!r}.")
    if not _is_finite_num(w_min) or not _is_finite_num(w_max) or float(w_min) <= 0.0 or float(w_min) > float(w_max):
        raise ValueError(f"Weight bounds must satisfy 0 < w_min <= w_max, got [{w_min!r}, {w_max!r}].")
    return float(alpha_0_u), float(min_n_eff), float(w_min), float(w_max)


def _prepare_negative_labels_temp(linker: Linker, labels_table_name: str | None) -> tuple[_Con, str | None, str, str | None, int]:
    if not labels_table_name:
        raise ValueError("labels_table_name must be provided.")
    if (con := _c.get_linker_duckdb_con(linker)) is None:
        raise ValueError("Linker db_api does not have an active DuckDB connection.")
    te = escape_identifier(labels_table_name)
    try:
        desc = con.execute(f"DESCRIBE {te}").fetchall()
    except Exception as e:
        raise ValueError(f"Failed to query labels table '{labels_table_name}': {e}") from e
    cnames = {str(r[0]).lower() for r in desc}
    so = getattr(linker, "_settings_obj", None)
    cis = getattr(so, "column_info_settings", None)
    uid_col = str(getattr(cis, "unique_id_column_name", None) or getattr(so, "unique_id_column_name", None) or "unique_id")
    src_col = getattr(cis, "source_dataset_column_name", None)
    if "clerical_match_score" not in cnames:
        return con, None, uid_col, (str(src_col) if isinstance(src_col, str) else None), 0
    int_sql_type = _linker_uid_int_sql_type(con, linker, uid_col)
    alias_map = _eval_label_alias_map(cnames, uid_col, src_col)
    uid_targets = {f"{uid_col.lower()}_l", f"{uid_col.lower()}_r"}
    proj_parts: list[str] = []
    for row in desc:
        cn = str(row[0])
        out_cn = alias_map.get(cn.lower(), cn)
        qc, qout = escape_identifier(cn), escape_identifier(out_cn)
        expr = f"TRY_CAST({qc} AS {int_sql_type})" if (int_sql_type is not None and out_cn.lower() in uid_targets) else qc
        proj_parts.append(f"{expr} AS {qout}" if expr != qout else qout)
    tmp_name = f"_fuse_neg_lbls_{uuid.uuid4().hex[:8]}"
    con.execute(f"CREATE OR REPLACE TEMP TABLE {escape_identifier(tmp_name)} AS SELECT {', '.join(proj_parts)} FROM {te} WHERE TRY_CAST(clerical_match_score AS DOUBLE) = 0.0")
    neg_cnt = int((con.execute(f"SELECT COUNT(*) FROM {escape_identifier(tmp_name)}").fetchone() or (0,))[0])
    return con, tmp_name, uid_col, (str(src_col) if isinstance(src_col, str) else None), neg_cnt


def _negative_pair_key_exprs(cols: Mapping[str, str], tbl_alias: str, uid_col: str, src_col: str | None) -> tuple[str, str, str, str, bool]:
    ul = escape_identifier(cols.get(f"{uid_col.lower()}_l", cols.get("unique_id_l", "unique_id_l")))
    ur = escape_identifier(cols.get(f"{uid_col.lower()}_r", cols.get("unique_id_r", "unique_id_r")))
    sc_l_key = f"{src_col.lower()}_l" if src_col else "source_dataset_l"
    sc_r_key = f"{src_col.lower()}_r" if src_col else "source_dataset_r"
    sl_col = cols.get(sc_l_key) or cols.get("source_dataset_l")
    sr_col = cols.get(sc_r_key) or cols.get("source_dataset_r")
    has_src = sl_col is not None and sr_col is not None
    sl_expr = f"COALESCE(CAST({tbl_alias}.{escape_identifier(sl_col)} AS VARCHAR), '')" if has_src and sl_col else "''"
    sr_expr = f"COALESCE(CAST({tbl_alias}.{escape_identifier(sr_col)} AS VARCHAR), '')" if has_src and sr_col else "''"
    return f"CAST({tbl_alias}.{ul} AS VARCHAR)", f"CAST({tbl_alias}.{ur} AS VARCHAR)", sl_expr, sr_expr, has_src


def _build_negative_obs_sql(con: _Con, pred_tbl: str, neg_tbl: str, uid_col: str, src_col: str | None, comps: Sequence[Any]) -> str:
    pe, ne = escape_identifier(pred_tbl), escape_identifier(neg_tbl)
    p_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {pe}").fetchall()}
    n_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {ne}").fetchall()}
    gamma_parts: list[str] = []
    for comp in comps:
        gname = str(getattr(comp, "_gamma_column_name", None) or f"gamma_{getattr(comp, 'output_column_name', '')}")
        actual_g = p_cols.get(gname.lower())
        gamma_parts.append(f"CAST(p.{escape_identifier(actual_g)} AS INTEGER)" if actual_g else "NULL::INTEGER")
    gamma_sql = ", ".join(gamma_parts)
    qs_col = n_cols.get("queue_source")
    pr_col = n_cols.get("sampling_propensity") or n_cols.get("propensity")
    if qs_col is None and pr_col is None:
        return f"SELECT CAST(p.match_weight AS DOUBLE) AS match_weight, NULL::VARCHAR AS queue_source, NULL::DOUBLE AS propensity, {gamma_sql} FROM {pe} p"
    pul, pur, psl, psr, p_has_src = _negative_pair_key_exprs(p_cols, "p", uid_col, src_col)
    nul, nur, nsl, nsr, n_has_src = _negative_pair_key_exprs(n_cols, "b", uid_col, src_col)
    qs_expr = f"CAST(b.{escape_identifier(qs_col)} AS VARCHAR)" if qs_col else "NULL::VARCHAR"
    pr_expr = f"TRY_CAST(b.{escape_identifier(pr_col)} AS DOUBLE)" if pr_col else "NULL::DOUBLE"
    src_cond = f" AND {psl} = lm.s_l AND {psr} = lm.s_r" if (p_has_src and n_has_src) else ""
    return (
        f"WITH lbl_meta AS ("
        f"SELECT u_l, s_l, u_r, s_r, MAX(queue_source) AS queue_source, MAX(propensity) AS propensity FROM ("
        f"SELECT {nul} AS u_l, {nsl} AS s_l, {nur} AS u_r, {nsr} AS s_r, {qs_expr} AS queue_source, {pr_expr} AS propensity FROM {ne} b "
        f"UNION ALL "
        f"SELECT {nur} AS u_l, {nsr} AS s_l, {nul} AS u_r, {nsl} AS s_r, {qs_expr} AS queue_source, {pr_expr} AS propensity FROM {ne} b"
        f") GROUP BY u_l, s_l, u_r, s_r"
        f") "
        f"SELECT CAST(p.match_weight AS DOUBLE) AS match_weight, lm.queue_source, lm.propensity, {gamma_sql} "
        f"FROM {pe} p LEFT JOIN lbl_meta lm ON {pul} = lm.u_l AND {pur} = lm.u_r{src_cond}"
    )


def _collect_negative_comp_obs(rows: Sequence[tuple[Any, ...]], comp_names: Sequence[str], *, w_min: float, w_max: float) -> dict[str, list[tuple[int, float]]]:
    obs: dict[str, list[tuple[int, float]]] = {cn: [] for cn in comp_names}
    for row in rows:
        w_i = compute_ipw_weight(row[1], row[0], propensity=row[2], w_min=w_min, w_max=w_max)
        for idx, cn in enumerate(comp_names):
            gv = row[3 + idx]
            if gv is not None and int(gv) >= 0:
                obs[cn].append((int(gv), w_i))
    return obs


def _column_base_name(cn: exp.Column, *, strip_lr: bool) -> str:
    db, tn, nm = cn.db.strip().lower(), cn.table.strip().lower(), cn.name.strip().lower()
    if not strip_lr:
        return tn if db in ("l", "r") and tn else nm
    if tn.endswith(("_l", "_r")):
        return tn[:-2].strip()
    return nm[:-2] if nm.endswith(("_l", "_r")) else nm


def _sql_referenced_cols(sql: str, *, strip_lr: bool) -> set[str]:
    cols: set[str] = set()
    with contextlib.suppress(Exception):
        for cn in sqlglot.parse_one(sql, read="duckdb").find_all(exp.Column):
            if col := _column_base_name(cn, strip_lr=strip_lr):
                cols.add(col)
    return cols


def _blocking_rule_columns(linker: Linker) -> set[str]:
    rules = getattr(getattr(linker, "_settings_obj", None), "_blocking_rules_to_generate_predictions", None) or ()
    cols: set[str] = set()
    for br in rules:
        sql = br.get("blocking_rule") if isinstance(br, Mapping) else (br if isinstance(br, str) else getattr(br, "blocking_rule_sql", None) or getattr(br, "sql_condition", None))
        if isinstance(sql, str) and sql.strip():
            cols |= _sql_referenced_cols(sql, strip_lr=False)
        arr = br.get("arrays_to_explode") if isinstance(br, Mapping) else (getattr(br, "arrays_to_explode", None) or getattr(br, "array_columns_to_explode", None))
        if isinstance(arr, (list, tuple)):
            cols.update(str(c).strip().lower() for c in arr if str(c).strip())
    return cols


def _comparison_columns(comp: Any) -> set[str]:
    cols: set[str] = set()
    for lv in getattr(comp, "comparison_levels", ()) or ():
        sql = getattr(lv, "sql_condition", None)
        if isinstance(sql, str) and sql.strip() and sql.strip().upper() != "ELSE":
            cols |= _sql_referenced_cols(sql, strip_lr=True)
    if not cols and (cn := str(getattr(comp, "output_column_name", None) or "").strip().lower()):
        cols.add(cn)
    return cols


def _shrink_comparison_u(comp: Any, nn: Sequence[Any], pr: Sequence[float | None], obs: Sequence[tuple[int, float]], *, alpha_0_u: float, min_n_eff: float) -> tuple[float, bool]:
    cname = str(getattr(comp, "output_column_name", None) or "")
    _, unfixed_lvs, sum_fixed = _validate_fixed_levels(nn, cname, "u")
    if not unfixed_lvs:
        return 0.0, False
    unfixed = [(lv, pv) for lv, pv in zip(nn, pr, strict=True) if not getattr(lv, "_fix_u_probability", False)]
    cvv_to_idx = {int(getattr(lv, "comparison_vector_value", -1)): i for i, (lv, _) in enumerate(unfixed)}
    unfixed_obs = [(cvv_to_idx[g], w) for g, w in obs if g in cvv_to_idx]
    n_eff = compute_kish_neff([w for _, w in unfixed_obs])
    if not _is_finite_num(n_eff) or n_eff < min_n_eff:
        return n_eff, False
    w_counts = [0.0] * len(unfixed)
    for idx, w in unfixed_obs:
        w_counts[idx] += w
    w_total = sum(w_counts)
    if not _is_finite_num(w_total) or w_total <= 0.0:
        return n_eff, False
    raw_priors = [float(pv) if pv is not None and _is_finite_num(pv) and pv > 0.0 else (1.0 / len(unfixed)) for _, pv in unfixed]
    pr_sum = sum(raw_priors)
    norm_priors = [r / pr_sum for r in raw_priors] if pr_sum > 0.0 else [1.0 / len(unfixed)] * len(unfixed)
    raw_post = [(n_eff * (wc / w_total) + alpha_0_u * u0) / (n_eff + alpha_0_u) for wc, u0 in zip(w_counts, norm_priors, strict=True)]
    residual_mass = max(len(unfixed) * PROB_EPSILON, 1.0 - sum_fixed)
    projected = _project_bounded_simplex(raw_post, residual_mass)
    for (lv, _), prob in zip(unfixed, projected, strict=True):
        _c.set_level_probability(lv, "u", prob)
        lv._trained_u_probabilities = [{"probability": prob, "description": "estimate u from pairwise labels (IPW)", "m_or_u": "u"}]
    return n_eff, True


def _apply_u_shrinkage_to_comps(
    comp_names: Sequence[str],
    comps: Sequence[Any],
    nn_list: Sequence[Sequence[Any]],
    priors: Sequence[Sequence[float | None]],
    obs_map: Mapping[str, Sequence[tuple[int, float]]],
    blocked_cols: set[str],
    *,
    alpha_0_u: float,
    min_n_eff: float,
) -> tuple[dict[str, dict[str, float | bool]], bool]:
    summary: dict[str, dict[str, float | bool]] = {}
    any_updated = False
    for cname, comp, nn, pr in zip(comp_names, comps, nn_list, priors, strict=True):
        c_obs = obs_map[cname]
        if blocked_cols and (_comparison_columns(comp) & blocked_cols):
            summary[cname] = {"n_eff": 0.0, "updated": False, "raw_count": float(len(c_obs)), "skipped_blocked": True}
            continue
        n_eff, updated = _shrink_comparison_u(comp, nn, pr, c_obs, alpha_0_u=alpha_0_u, min_n_eff=min_n_eff)
        summary[cname] = {"n_eff": n_eff, "updated": updated, "raw_count": float(len(c_obs))}
        any_updated = any_updated or updated
    return summary, any_updated


def estimate_u_from_pairwise_labels(
    linker: Linker,
    labels_table_name: str | None = None,
    *,
    enable_u_learning: bool = False,
    alpha_0_u: float = DEFAULT_U_ALPHA_0,
    min_n_eff: float = DEFAULT_U_MIN_NEFF,
    w_min: float = IPW_WEIGHT_MIN,
    w_max: float = IPW_WEIGHT_MAX,
    allow_blocked_comparisons: bool = False,
    **kw: Any,
) -> dict[str, dict[str, float | bool]]:
    """Update non-blocked u-probabilities from 0.0 labels via IPW-weighted Dirichlet shrinkage gated by Kish n_eff."""
    if not enable_u_learning:
        return {}
    a0, gate, lo_w, hi_w = _validate_u_learning_params(alpha_0_u, min_n_eff, w_min, w_max)
    tbl = labels_table_name or kw.get("labels_table")
    before = _c.splink_table_names(linker)
    con, neg_tbl, uid_col, src_col, neg_cnt = _prepare_negative_labels_temp(linker, tbl)
    comps = list(getattr(getattr(linker, "_settings_obj", None), "comparisons", None) or ())
    sdf: _c.SplinkDataFrame | None = None
    try:
        if neg_tbl is None or not comps or float(neg_cnt) < gate:
            return {}
        nn_list = [[lv for lv in getattr(c, "comparison_levels", ()) if not getattr(lv, "is_null_level", False)] for c in comps]
        saved_priors, priors = _snapshot_level_priors(nn_list, "u")
        comp_names = [str(getattr(c, "output_column_name", None) or f"comp_{i}") for i, c in enumerate(comps)]
        for cname, nn in zip(comp_names, nn_list, strict=True):
            _validate_fixed_levels(nn, cname, "u")
        try:
            sdf = _run_unfloored_labels_pipeline(linker, neg_tbl)
            rows = con.execute(_build_negative_obs_sql(con, sdf.physical_name, neg_tbl, uid_col, src_col, comps)).fetchall()
            has_calibrated_prop = bool(rows) and all(r[2] is not None and _is_finite_num(r[2]) and float(r[2]) > 0.0 for r in rows)
            blocked_cols = set() if (allow_blocked_comparisons or has_calibrated_prop) else _blocking_rule_columns(linker)
            obs_map = _collect_negative_comp_obs(rows, comp_names, w_min=lo_w, w_max=hi_w)
            summary, any_updated = _apply_u_shrinkage_to_comps(comp_names, comps, nn_list, priors, obs_map, blocked_cols, alpha_0_u=a0, min_n_eff=gate)
            if any_updated:
                clamp_linker_probabilities(linker)
            return summary
        except Exception:
            _restore_level_priors(saved_priors, "u")
            raise
    finally:
        _c.drop_sdfs(sdf)
        drop_rel(con, neg_tbl)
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


def _normalize_prior_input_map(input_tables: Any) -> dict[str, Any]:
    if isinstance(input_tables, Mapping):
        return dict(input_tables)
    if isinstance(input_tables, (list, tuple)):
        return {str(t): t for t in input_tables}
    return {}


def _count_target_rows(con: _Con, target: Any) -> int:
    if isinstance(target, str):
        row = con.execute(f"SELECT count(*) FROM {escape_identifier(target)}").fetchone()
        return int(row[0]) if row and row[0] is not None else 0
    row = target.aggregate("count(*)").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _prior_candidate_denom(cnts: Sequence[int], link_type: str) -> int:
    if link_type in ("link", "link_only"):
        return sum(cnts[i] * cnts[j] for i in range(len(cnts)) for j in range(i + 1, len(cnts)))
    tot = sum(cnts)
    return (tot * (tot - 1)) // 2


def _build_prior_targets(con: _Con, table_name: str, cols: list[str], cl: dict[str, str], kw: dict[str, Any], non_empty_map: Mapping[str, Any]) -> tuple[str, Any, str]:
    uc = _resolve_prior_uid(con, table_name, cl, kw)
    link_type = normalize_link_mode(kw.get("link_type"))
    src_col_low = str(kw.get("source_dataset_column_name") or (kw.get("cfg") or {}).get("source_dataset_column_name") or "source_dataset").lower()
    skip_src = frozenset({"source_dataset", src_col_low})
    if len(non_empty_map) > 1:
        t_desc = {k: _describe_cols_types(con, v) for k, v in non_empty_map.items()}
        if link_type in ("dedupe", "dedupe_only"):
            tgt_map, _ = _project_union_targets(con, non_empty_map, t_desc, synth_uid=False, skip_src_cols=skip_src)
            rels = list(tgt_map.values())
            unioned = rels[0]
            for r in rels[1:]:
                unioned = unioned.union(r)
            return "__fuse_uid", {"_prior": unioned.project("row_number() OVER () AS __fuse_uid, *")}, "dedupe_only"
        if uc is not None and not all(uc.lower() in {c.lower() for c, _ in cs} for cs in t_desc.values()):
            uc = None
        lt = "link_only" if link_type in ("link", "link_only") else link_type
        synth_uid = uc is None
        tgt_map, union_cols = _project_union_targets(con, non_empty_map, t_desc, synth_uid=synth_uid, skip_src_cols=skip_src)
        eff_uc = "__fuse_uid" if synth_uid or uc is None else union_cols[uc.lower()][0]
        return eff_uc, tgt_map, lt
    only_tbl = next(iter(non_empty_map.values())) if len(non_empty_map) == 1 else table_name
    if isinstance(only_tbl, str):
        only_cols = [str(r[0]) for r in con.execute(f"DESCRIBE {escape_identifier(only_tbl)}").fetchall()]
        only_cl = {c.lower(): c for c in only_cols}
        only_uc = _resolve_prior_uid(con, only_tbl, only_cl, kw)
        if only_uc is not None:
            return only_uc, only_tbl, "dedupe_only"
        proj = ", ".join(escape_identifier(c) for c in only_cols)
        return "__fuse_uid", {"_prior": con.sql(f"SELECT row_number() OVER () AS __fuse_uid, {proj} FROM {escape_identifier(only_tbl)}")}, "dedupe_only"
    return "__fuse_uid", {"_prior": only_tbl.project("row_number() OVER () AS __fuse_uid, *")}, "dedupe_only"


def _resolve_prior_rules(cols: list[str], cl: dict[str, str], deterministic_matching_rules: Any) -> list[Any]:
    if (dr := deterministic_matching_rules) is None:
        c = cl.get("surname") or cl.get("email") or next((x for x in cols if x.lower() not in _ID_SKIP), None)
        raw_rules: list[Any] = [f"l.{escape_identifier(c)} = r.{escape_identifier(c)}"] if c else []
    else:
        raw_rules = [dr] if isinstance(dr, (str, _c.BlockingRuleCreator, dict)) else list(dr)
    return [x for r in raw_rules if r and (not isinstance(r, str) or r.strip()) and (b := _build_blocking_rule_creator(r)) for x in (b if isinstance(b, list) else [b])]


def _probe_prior_counts(con: _Con, table_name: str, it_map: Mapping[str, Any]) -> tuple[int, dict[str, Any], list[int]]:
    if len(it_map) > 1:
        row_counts: dict[str, int] = {}
        for k, v in it_map.items():
            try:
                row_counts[k] = _count_target_rows(con, v)
            except Exception as e:
                raise ValueError(f"Failed to query table '{v}': {e}") from e
        tot = sum(row_counts.values())
        non_empty = {k: v for k, v in it_map.items() if row_counts[k] > 0}
        return tot, non_empty, [row_counts[k] for k in non_empty]
    try:
        tot = _count_target_rows(con, table_name)
    except Exception as e:
        raise ValueError(f"Failed to query table '{table_name}': {e}") from e
    return tot, {}, [tot] if tot > 0 else []


def _cleanup_prior_linker(con: _Con, lnk: Any, table_name: str, input_tables: Any) -> None:
    with contextlib.suppress(Exception):
        getattr(con, "_raw", con).unregister("result_df")
    drop_rel(con, "result_df")
    if lnk is not None:
        extra = input_tables.values() if isinstance(input_tables, dict) else (input_tables if isinstance(input_tables, (list, tuple, set)) else ())
        caller_tbls = {table_name, *extra}
        for s in (getattr(lnk, "_input_tables_dict", None) or {}).values():
            if getattr(s, "physical_name", None) not in caller_tbls:
                _c.drop_sdfs(s, force=True)
    _c.drop_created_tables(con, lnk)


def _run_prior_linker_estimate(con: _Con, tgt: Any, lt: str, uc: str, rules: list[Any], recall: float, tot: int, rsp: float) -> tuple[Any, float]:
    lnk = create_splink_linker(con, tgt, {"link_type": lt, "unique_id_column_name": uc, "comparisons": []}, validate_settings=False)
    try:
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            lnk.training.estimate_probability_two_random_records_match(rules, recall=recall, record_sample_proportion=1.0 if tot <= 100_000 else rsp)
    except ValueError as ve:
        if "recall must be at least" in str(ve):
            return lnk, 1.0 - 1e-9
        raise
    rp = getattr(getattr(lnk, "_settings_obj", None), "_probability_two_random_records_match", None)
    return lnk, float(max(1e-9, min(1.0 - 1e-9, float(rp) if _is_finite_num(rp) else 0.0001)))


def estimate_probability_two_random_records_match(con: _Con, table_name: str, deterministic_matching_rules: Any = None, recall: float = 1.0, **kw: Any) -> float:
    rsp = float(kw.get("record_sample_proportion", 1.0))
    input_tables = kw.get("input_tables")
    if not (0.0 < recall <= 1.0) or not (0.0 < rsp <= 1.0):
        raise ValueError(f"{'recall' if not (0.0 < recall <= 1.0) else 'record_sample_proportion'} must be in (0.0, 1.0]")
    it_map = _normalize_prior_input_map(input_tables)
    tot, non_empty_map, active_cnts = _probe_prior_counts(con, table_name, it_map)
    if tot == 0:
        raise ValueError(f"Table '{table_name}' contains 0 records.")
    link_mode = normalize_link_mode(kw.get("link_type"))
    if _prior_candidate_denom(active_cnts, link_mode if len(it_map) > 1 else "dedupe_only") <= 0:
        return 1e-9
    cols = [str(r[0]) for r in con.execute(f"DESCRIBE {escape_identifier(table_name)}").fetchall()]
    rules = _resolve_prior_rules(cols, {c.lower(): c for c in cols}, deterministic_matching_rules)
    if not rules:
        return 1e-9
    uc, tgt, lt = _build_prior_targets(con, table_name, cols, {c.lower(): c for c in cols}, kw, non_empty_map)
    lnk: Any = None
    try:
        lnk, est = _run_prior_linker_estimate(con, tgt, lt, uc, rules, recall, tot, rsp)
        return est
    except Exception as exc:
        if re.search(r"\b1\s*=\s*0\b", " ".join(getattr(r, "sql_condition", None) or str(r) for r in rules)):
            return 1e-9
        logger.warning("Prior estimation failed: %s; falling back to 0.001", exc)
        return 0.001
    finally:
        _cleanup_prior_linker(con, lnk, table_name, input_tables)


def _normalize_truth_space_records(rows: list[_Rec]) -> list[_Rec]:
    for r in rows:
        if _is_finite_num(tt := r.get("truth_threshold")):
            r["truth_threshold"] = round(float(tt), 6)
    return rows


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
            return _normalize_truth_space_records(sdf.as_record_list())
        finally:
            _c.drop_sdfs(sdf)
            drop_rel(con, "__splink__labels_with_predictions")


def _clean_metric_float(v: float) -> float:
    return round(0.0 if math.isnan(v) or math.isinf(v) else v, 6)


def compute_pr_auc(val: Sequence[_Rec]) -> float:
    pr_prev = 0.0
    raw_auc = 0.0
    for r in sorted(val, key=lambda x: (float(x["truth_threshold"]), -float(x.get("recall") or 0.0)), reverse=True):
        rv = float(r.get("recall") or 0.0)
        dm = float(r.get("tp") or 0.0) + float(r.get("fp") or 0.0)
        pv = float(r.get("precision") or 0.0) if dm > 0.0 else 1.0
        if not math.isnan(rv) and not math.isnan(pv) and rv > pr_prev:
            raw_auc += (rv - pr_prev) * pv
            pr_prev = rv
    return round(max(0.0, min(1.0, raw_auc)), 6)


_compute_pr_auc = compute_pr_auc


def extract_truth_space_metrics_at_threshold(recs: list[_Rec], threshold_weight: float | None = 0.0) -> dict[str, float]:
    ftw = float(threshold_weight) if threshold_weight is not None else 0.0
    ks = ("precision", "recall", "f1", "f0_5", "f2", "mcc", "pr_auc", "max_f1", "optimal_threshold_weight")
    zero = dict(zip(ks, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ftw), strict=True))
    if not recs:
        return zero
    val = [r for r in recs if r.get("truth_threshold") is not None]
    if not val:
        return zero
    auc = compute_pr_auc(val)
    bf1 = max(val, key=lambda r: (_clean_metric_float(float(r.get("f1") or 0.0)), _clean_metric_float(float(r.get("accuracy") or 0.0)), float(r["truth_threshold"])))
    mf1 = _clean_metric_float(float(bf1.get("f1") or 0.0))
    otw = round(float(bf1["truth_threshold"]), 4)
    if threshold_weight is None:
        row = bf1
    else:
        qual = [r for r in val if float(r["truth_threshold"]) >= ftw - 1e-6]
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
        f"SELECT bc.band_id, CASE WHEN bc.n_decided > 0.0 AND bp.n_pop > 0.0 THEN GREATEST(bp.n_pop, bc.n_decided) / bc.n_decided "
        f"WHEN bc.n_decided > 0.0 AND bp.n_pop IS NULL THEN 1.0::DOUBLE ELSE 0.0::DOUBLE END AS ht_weight "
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


def _check_ht_band_coverage(con: _Con, pops: Mapping[int, float], pops_sql: str, band_expr: str) -> bool:
    if pops:
        invalid_sql = (
            f"SELECT bc.band_id, bp.n_pop, bc.n_decided FROM ("
            f"SELECT {band_expr} AS band_id, COUNT(*) AS n_decided FROM __fuse_ht_labels_with_predictions "
            f"WHERE clerical_match_score IS NOT NULL AND match_weight IS NOT NULL GROUP BY 1"
            f") bc LEFT JOIN ({pops_sql}) bp ON bp.band_id = bc.band_id "
            f"WHERE bc.n_decided > 0 AND (bc.band_id IS NULL OR bc.band_id < 0 OR bp.n_pop IS NULL OR bp.n_pop <= 0.0) LIMIT 1"
        )
        if (bad := con.execute(invalid_sql).fetchone()) is not None:
            raise ValueError(f"Holdout band {bad[0]} has non-positive population N_h={bad[1]} for {int(bad[2])} decided label(s).")
    if any(v > 0.0 for v in pops.values()):
        missing_sql = (
            f"SELECT 1 FROM ({pops_sql}) bp "
            f"LEFT JOIN (SELECT {band_expr} AS band_id, COUNT(*) AS n_decided FROM __fuse_ht_labels_with_predictions "
            f"WHERE clerical_match_score IS NOT NULL AND match_weight IS NOT NULL GROUP BY 1) bc "
            f"ON bc.band_id = bp.band_id WHERE bp.n_pop > 0.0 AND COALESCE(bc.n_decided, 0) = 0 LIMIT 1"
        )
        if con.execute(missing_sql).fetchone() is not None:
            return False
    return True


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
            if not _check_ht_band_coverage(con, pops, pops_sql, band_expr):
                return []
            q_sql = _ht_truth_space_query_sql(pops_sql, fb_expr, band_expr, threshold_actual, tt_adj_expr)
            return _normalize_truth_space_records(cast("list[_Rec]", con.sql(q_sql).to_arrow_table().to_pylist()))
        finally:
            drop_rel(con, "__fuse_ht_labels_with_predictions")


def _ns_expr(col: str) -> str:
    return f"LOWER(regexp_replace(TRIM(CAST({col} AS VARCHAR)), '^(src_|norm_)', '', 'i'))"


def _tuid_expr(col_expr: str, src_expr: str) -> str:
    u_str = f"CAST({col_expr} AS VARCHAR)"
    return f"CASE WHEN {src_expr} IS NULL OR TRIM(CAST({src_expr} AS VARCHAR)) = '' THEN {u_str} ELSE ({_ns_expr(src_expr)} || ':' || {u_str}) END"


def _nuid_strip_expr(col_expr: str, src_expr: str) -> str:
    u_str = f"CAST({col_expr} AS VARCHAR)"
    pfx = f"({_ns_expr(src_expr)} || ':')"
    return (
        f"CASE WHEN {src_expr} IS NULL OR TRIM(CAST({src_expr} AS VARCHAR)) = '' THEN {u_str} "
        f"WHEN STARTS_WITH(LOWER({u_str}), {pfx}) THEN ({pfx} || SUBSTR({u_str}, LENGTH({pfx}) + 1)) "
        f"WHEN STARTS_WITH(LOWER({u_str}), 'src_' || {pfx}) THEN ({pfx} || SUBSTR({u_str}, LENGTH({pfx}) + 5)) "
        f"WHEN STARTS_WITH(LOWER({u_str}), 'norm_' || {pfx}) THEN ({pfx} || SUBSTR({u_str}, LENGTH({pfx}) + 6)) "
        f"ELSE ({pfx} || {u_str}) END"
    )


def _nuid_src_strip_expr(col_expr: str, src_expr: str) -> str:
    u_str = f"regexp_replace(CAST({col_expr} AS VARCHAR), '^(src_|norm_)', '', 'i')"
    return f"CASE WHEN {src_expr} IS NULL OR TRIM(CAST({src_expr} AS VARCHAR)) = '' THEN {u_str} ELSE ({_ns_expr(src_expr)} || ':' || {u_str}) END"


def _pairwise_truth_ctes_sql(con: _Con, scored_table: str, truth_table: str, uid_col: str, clean_truth_sql: str, **kw: Any) -> tuple[str, int]:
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
        ns, nsl, nsr = _ns_expr("source_dataset"), _ns_expr("s.source_dataset_l"), _ns_expr("s.source_dataset_r")
        cnts = [int(r[0]) for r in con.execute(f"SELECT COUNT(*) FROM {te} GROUP BY {ns}").fetchall()]
        nt, multi = sum(cnts), len(cnts) > 1
        default_mode = ("link_and_dedupe" if con.execute(f"SELECT 1 FROM {se} s WHERE {nsl} = {nsr} LIMIT 1").fetchone() is not None else "link_only") if multi else "link_and_dedupe"
        mode = link_type or default_mode
        if mode == "link_and_dedupe":
            tl, pc, sn_cond = max(1, (nt * (nt - 1)) // 2), "l.truth_cid = r.truth_cid AND (l.src < r.src OR (l.src = r.src AND l.uid < r.uid))", "TRUE"
        elif mode == "dedupe_only":
            tl, pc, sn_cond = max(1, sum((c * (c - 1)) // 2 for c in cnts)), "l.truth_cid = r.truth_cid AND l.src = r.src AND l.uid < r.uid", f"{nsl} = {nsr}"
        else:
            tl, pc, sn_cond = max(1, sum(cnts[i] * cnts[j] for i in range(len(cnts)) for j in range(i + 1, len(cnts)))), "l.truth_cid = r.truth_cid AND l.src < r.src", f"{nsl} != {nsr}"
        tu = _tuid_expr(ue, "source_dataset")
        rl_raw, rr_raw = _tuid_expr(sul_e, "s.source_dataset_l"), _tuid_expr(sur_e, "s.source_dataset_r")
        rl_ss, rr_ss = _nuid_src_strip_expr(sul_e, "s.source_dataset_l"), _nuid_src_strip_expr(sur_e, "s.source_dataset_r")
        rl_st, rr_st = _nuid_strip_expr(sul_e, "s.source_dataset_l"), _nuid_strip_expr(sur_e, "s.source_dataset_r")
        ul_res, ur_res = "COALESCE(tl0.uid, tl1.uid, tl2.uid)", "COALESCE(tr0.uid, tr1.uid, tr2.uid)"
        cid_l, cid_r = "COALESCE(tl0.truth_cid, tl1.truth_cid, tl2.truth_cid)", "COALESCE(tr0.truth_cid, tr1.truth_cid, tr2.truth_cid)"
        sn_sql = (
            f"SELECT LEAST({ul_res}, {ur_res}) AS uid_l, GREATEST({ul_res}, {ur_res}) AS uid_r, "
            f"MAX(CAST(s.match_weight AS DOUBLE)) AS match_weight, "
            f"MAX(CASE WHEN {cid_l} IS NOT NULL AND {cid_l} = {cid_r} THEN 1.0::DOUBLE ELSE 0.0::DOUBLE END) AS clerical_match_score "
            f"FROM {se} s "
            f"LEFT JOIN tn tl0 ON {rl_raw} = tl0.uid LEFT JOIN tn tl1 ON tl0.uid IS NULL AND {rl_ss} = tl1.uid LEFT JOIN tn tl2 ON tl0.uid IS NULL AND tl1.uid IS NULL AND {rl_st} = tl2.uid "
            f"LEFT JOIN tn tr0 ON {rr_raw} = tr0.uid LEFT JOIN tn tr1 ON tr0.uid IS NULL AND {rr_ss} = tr1.uid LEFT JOIN tn tr2 ON tr0.uid IS NULL AND tr1.uid IS NULL AND {rr_st} = tr2.uid "
            f"WHERE {ul_res} IS NOT NULL AND {ur_res} IS NOT NULL AND {ul_res} != {ur_res} AND ({sn_cond}) "
            f"GROUP BY LEAST({ul_res}, {ur_res}), GREATEST({ul_res}, {ur_res})"
        )
        ctes = f"WITH tn AS (SELECT {ns} AS src, {tu} AS uid, {clean_truth_sql} AS truth_cid FROM {te}), pp AS (SELECT LEAST(l.uid, r.uid) AS uid_l, GREATEST(l.uid, r.uid) AS uid_r FROM tn l JOIN tn r ON {pc} WHERE l.truth_cid IS NOT NULL), sn AS ({sn_sql})"
        return ctes, tl
    nt = int((con.execute(f"SELECT COUNT(*) FROM {te}").fetchone() or (0,))[0])
    tl = max(1, (nt * (nt - 1)) // 2)
    tu, sul, sur = f"CAST({ue} AS VARCHAR)", f"CAST({sul_e} AS VARCHAR)", f"CAST({sur_e} AS VARCHAR)"
    sn_sql = (
        f"SELECT LEAST({sul}, {sur}) AS uid_l, GREATEST({sul}, {sur}) AS uid_r, "
        f"MAX(CAST(s.match_weight AS DOUBLE)) AS match_weight, "
        f"MAX(CASE WHEN tl.truth_cid IS NOT NULL AND tl.truth_cid = tr.truth_cid THEN 1.0::DOUBLE ELSE 0.0::DOUBLE END) AS clerical_match_score "
        f"FROM {se} s JOIN tn tl ON {sul} = tl.uid JOIN tn tr ON {sur} = tr.uid "
        f"WHERE {sul} != {sur} GROUP BY LEAST({sul}, {sur}), GREATEST({sul}, {sur})"
    )
    ctes = f"WITH tn AS (SELECT {tu} AS uid, {clean_truth_sql} AS truth_cid FROM {te}), pp AS (SELECT LEAST(l.uid, r.uid) AS uid_l, GREATEST(l.uid, r.uid) AS uid_r FROM tn l JOIN tn r ON l.truth_cid = r.truth_cid AND l.uid < r.uid WHERE l.truth_cid IS NOT NULL), sn AS ({sn_sql})"
    return ctes, tl


def compute_splink_pairwise_truth_space(con: _Con, scored_table: str, truth_table: str, uid_col: str, clean_truth_sql: str, **kw: Any) -> list[_Rec]:
    ctes, tl = _pairwise_truth_ctes_sql(con, scored_table, truth_table, uid_col, clean_truth_sql, **kw)
    q = f"{ctes} SELECT clerical_match_score, TRUE AS found_by_blocking_rules, match_weight FROM sn UNION ALL SELECT 1.0::DOUBLE, FALSE, -999.0::DOUBLE FROM pp p WHERE NOT EXISTS (SELECT 1 FROM sn s WHERE s.uid_l = p.uid_l AND s.uid_r = p.uid_r)"
    return compute_splink_truth_space_from_scored(con, q, total_labels=tl)


def _exact_point_metrics_from_counts(tp: float, fp: float, p: float, total_labels: float, base: Mapping[str, float]) -> dict[str, float]:
    fn = max(0.0, p - tp)
    n = max(0.0, total_labels - p)
    tn = max(0.0, n - fp)
    if p <= 0.0:
        return {**base, "precision": 0.0, "recall": 0.0, "f1": 0.0, "f0_5": 0.0, "f2": 0.0, "mcc": 0.0}
    pr = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
    rc = tp / p
    f1 = (2.0 * tp) / (2.0 * tp + fn + fp) if (2.0 * tp + fn + fp) > 0.0 else 0.0
    f0_5 = (1.25 * tp) / (1.25 * tp + 0.25 * fn + fp) if (1.25 * tp + 0.25 * fn + fp) > 0.0 else 0.0
    f2 = (5.0 * tp) / (5.0 * tp + 4.0 * fn + fp) if (5.0 * tp + 4.0 * fn + fp) > 0.0 else 0.0
    mcc_denom = (tp + fp) * p * n * (tn + fn)
    mcc = ((tp * tn) - (fp * fn)) / math.sqrt(mcc_denom) if mcc_denom > 0.0 else 0.0
    return {**base, "precision": _clean_metric_float(pr), "recall": _clean_metric_float(rc), "f1": _clean_metric_float(f1), "f0_5": _clean_metric_float(f0_5), "f2": _clean_metric_float(f2), "mcc": _clean_metric_float(mcc)}


def compute_splink_pairwise_truth_metrics(con: _Con, scored_table: str, truth_table: str, uid_col: str, clean_truth_sql: str, **kw: Any) -> dict[str, float]:
    ctes, tl = _pairwise_truth_ctes_sql(con, scored_table, truth_table, uid_col, clean_truth_sql, **kw)
    q = f"{ctes} SELECT clerical_match_score, TRUE AS found_by_blocking_rules, match_weight FROM sn UNION ALL SELECT 1.0::DOUBLE, FALSE, -999.0::DOUBLE FROM pp p WHERE NOT EXISTS (SELECT 1 FROM sn s WHERE s.uid_l = p.uid_l AND s.uid_r = p.uid_r)"
    recs = compute_splink_truth_space_from_scored(con, q, total_labels=tl)
    raw_tw = kw.get("threshold_weight", 0.0)
    base = extract_truth_space_metrics_at_threshold(recs, threshold_weight=raw_tw)
    if raw_tw is None or not recs:
        return base
    tw = float(raw_tw)
    agg_sql = (
        f"{ctes}, "
        f"unblocked_pos AS (SELECT COUNT(*)::DOUBLE AS cnt FROM pp p WHERE NOT EXISTS (SELECT 1 FROM sn s WHERE s.uid_l = p.uid_l AND s.uid_r = p.uid_r)), "
        f"sn_agg AS ("
        f"SELECT COUNT(*) FILTER (WHERE s.match_weight >= ? AND s.clerical_match_score >= 0.5)::DOUBLE AS tp, "
        f"COUNT(*) FILTER (WHERE s.match_weight >= ? AND s.clerical_match_score < 0.5)::DOUBLE AS fp, "
        f"COUNT(*) FILTER (WHERE s.clerical_match_score >= 0.5)::DOUBLE AS sn_pos "
        f"FROM sn s"
        f") "
        f"SELECT sa.tp, sa.fp, sa.sn_pos + up.cnt FROM sn_agg sa CROSS JOIN unblocked_pos up"
    )
    row = con.execute(agg_sql, [tw, tw]).fetchone()
    if row is None:
        return base
    return _exact_point_metrics_from_counts(float(row[0] or 0.0), float(row[1] or 0.0), float(row[2] or 0.0), float(tl), base)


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
        return _normalize_truth_space_records(cast("list[_Rec]", df.as_record_list()))
    finally:
        _c.drop_sdfs(df)
        drop_rel(con, tmp)
        _c.drop_created_tables(con, linker, before)


def resolve_int_uid_sql_type(raw_types: Sequence[str]) -> str | None:
    if not raw_types:
        return None
    ups = [t.strip().upper() for t in raw_types]
    if any(u not in _INT_SQL_TYPES for u in ups):
        return None
    if any(u in ("UHUGEINT", "UINT128") for u in ups):
        return "UHUGEINT" if all(u.startswith("U") for u in ups) else "HUGEINT"
    if any(u in ("HUGEINT", "INT128") for u in ups):
        return "HUGEINT"
    has_ubig = any(u == "UBIGINT" for u in ups)
    has_signed = any(not u.startswith("U") for u in ups)
    if has_ubig and has_signed:
        return "HUGEINT"
    return "UBIGINT" if has_ubig else "BIGINT"


def _linker_uid_int_sql_type(con: _Con, linker: Linker, uid_col: str) -> str | None:
    uid_low = uid_col.lower()
    found: list[str] = []
    for sdf in (getattr(linker, "_input_tables_dict", None) or {}).values():
        pn = getattr(sdf, "physical_name", None)
        if not isinstance(pn, str) or not pn:
            continue
        with contextlib.suppress(Exception):
            for col_name, col_type, *_ in con.execute(f"DESCRIBE {escape_identifier(pn)}").fetchall():
                if str(col_name).lower() == uid_low:
                    found.append(str(col_type).strip().upper())
                    break
    return resolve_int_uid_sql_type(found)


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
    int_sql_type = _linker_uid_int_sql_type(con, linker, uid_col)
    alias_map = _eval_label_alias_map(cnames, uid_col, src_col)
    uid_targets = {f"{uid_col.lower()}_l", f"{uid_col.lower()}_r"}
    proj_parts: list[str] = []
    for row in con.execute(f"DESCRIBE {te}").fetchall():
        cn = str(row[0])
        out_cn = alias_map.get(cn.lower(), cn)
        qc = escape_identifier(cn)
        qout = escape_identifier(out_cn)
        expr = f"TRY_CAST({qc} AS {int_sql_type})" if (int_sql_type is not None and out_cn.lower() in uid_targets) else qc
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


def _holdout_band_select_expr(con: _Con, le: str, cp_case: str, *, require_bands: bool = False) -> tuple[str, bool]:
    has_valid_band = con.execute(f"SELECT 1 FROM {le} WHERE band_id IS NOT NULL AND CAST(band_id AS INTEGER) >= 0 LIMIT 1").fetchone() is not None
    strict_band = require_bands or has_valid_band
    if strict_band and con.execute(f"SELECT 1 FROM {le} WHERE band_id IS NULL OR CAST(band_id AS INTEGER) < 0 LIMIT 1").fetchone() is not None:
        raise ValueError("Holdout labels contain missing or negative band_id while band metadata is present; refusing to re-bin by current match_weight.")
    if strict_band:
        return "MAX(bl.band_id)", True
    return cp_case, False


def _build_holdout_band_join_sql(con: _Con, pred_tbl: str, lbl_tbl: str, uid_col: str, cutpoints: Sequence[float], *, require_bands: bool = False) -> str:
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
    band_sel, _ = _holdout_band_select_expr(con, le, cp_case, require_bands=require_bands)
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
        f"{band_sel} AS band_id "
        f"FROM {pe} p LEFT JOIN band_lookup bl ON CAST(p.{pul} AS VARCHAR) = bl.u_l AND CAST(p.{pur} AS VARCHAR) = bl.u_r{ps_cond} "
        f"GROUP BY p.{pul}, p.{pur}{ps_grp}, p.clerical_match_score, p.match_weight, p.found_by_blocking_rules"
    )


def score_holdout_labels_with_linker(linker: Linker, labels_table_name: str, *, cutpoints: Sequence[float] = (-4.0, 0.0, 4.0), require_bands: bool = False) -> list[_Rec]:
    before = _c.splink_table_names(linker)
    con, tmp_tbl, uid_col, decided = _prepare_eval_labels_temp(linker, labels_table_name)
    sdf: _c.SplinkDataFrame | None = None
    try:
        if decided == 0:
            return []
        sdf = _run_unfloored_labels_pipeline(linker, tmp_tbl)
        join_sql = _build_holdout_band_join_sql(con, sdf.physical_name, tmp_tbl, uid_col, cutpoints, require_bands=require_bands)
        rows = cast("list[_Rec]", con.sql(join_sql).to_arrow_table().to_pylist())
        if any(r.get("band_id") is None or int(r["band_id"]) < 0 for r in rows):
            raise ValueError("Scored holdout labels are missing valid non-negative band_id assignments.")
        return rows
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
        join_sql = _build_holdout_band_join_sql(con, sdf.physical_name, tmp_tbl, uid_col, cutpoints, require_bands=bool(_normalize_band_populations(band_populations)))
        recs = compute_horvitz_thompson_truth_space_from_scored(con, join_sql, band_populations, match_weight_round_to_nearest=match_weight_round_to_nearest)
        return recs, extract_truth_space_metrics_at_threshold(recs, threshold_weight=threshold_weight)
    finally:
        _c.drop_sdfs(sdf)
        drop_rel(con, tmp_tbl)
        _c.drop_created_tables(con, linker, before)


def evaluate_labeled_calibration(linker: Linker, labels_table_name: str) -> dict[str, float] | None:
    """Compute labeled Brier score, PR-AUC, and max-F1 over decided pairs with both classes present."""
    before = _c.splink_table_names(linker)
    con, tmp_tbl, _uid_col, decided = _prepare_eval_labels_temp(linker, labels_table_name)
    sdf: _c.SplinkDataFrame | None = None
    try:
        if decided == 0:
            return None
        sdf = _run_unfloored_labels_pipeline(linker, tmp_tbl)
        pe = escape_identifier(sdf.physical_name)
        agg_sql = (
            f"SELECT "
            f"COUNT(*) FILTER (WHERE TRY_CAST(clerical_match_score AS DOUBLE) >= 0.5), "
            f"COUNT(*) FILTER (WHERE TRY_CAST(clerical_match_score AS DOUBLE) < 0.5), "
            f"AVG(POWER(CAST(match_probability AS DOUBLE) - CASE WHEN TRY_CAST(clerical_match_score AS DOUBLE) >= 0.5 THEN 1.0 ELSE 0.0 END, 2)) "
            f"FROM {pe} WHERE clerical_match_score IS NOT NULL AND match_probability IS NOT NULL"
        )
        row = con.execute(agg_sql).fetchone()
        if not row or int(row[0] or 0) == 0 or int(row[1] or 0) == 0 or not _is_finite_num(row[2]):
            return None
        ts_sql = (
            f"SELECT CAST(clerical_match_score AS DOUBLE) AS clerical_match_score, TRUE AS found_by_blocking_rules, CAST(match_weight AS DOUBLE) AS match_weight FROM {pe} WHERE clerical_match_score IS NOT NULL AND match_weight IS NOT NULL"
        )
        recs = compute_splink_truth_space_from_scored(con, ts_sql, match_weight_round_to_nearest=0.1)
        metrics = extract_truth_space_metrics_at_threshold(recs, threshold_weight=None)
        return {"brier": float(row[2]), "pr_auc": float(metrics["pr_auc"]), "max_f1": float(metrics["max_f1"])}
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
    if any(isinstance(n, (exp.Query, exp.AggFunc, exp.Window, exp.ByteString)) for n in ast.walk()):
        raise ValueError("Profile column expression must be a scalar expression without subqueries, aggregates, windows, or escape strings.")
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
