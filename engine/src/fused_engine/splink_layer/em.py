"""Splink Layer Blocking Analysis, EM / Random-Sampling u / Dirichlet m Estimation & Prior Estimation."""

from __future__ import annotations

import contextlib
import logging
import math
import re
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeGuard, cast

import duckdb
import splink.blocking_analysis as ba
import sqlglot
from splink import DuckDBAPI
from sqlglot import exp

from fused_engine.sqlutil import (
    drop_rel,
    escape_identifier,
    normalize_link_mode,
    resolve_unique_id_col,
    validate_arrays_to_explode,
)

from . import _compat as _c
from .predict import create_splink_linker
from .settings import _build_blocking_rule_creator, create_custom_blocking_rule
from .type_align import (
    describe_cols_types,
    deterministic_synth_uid_expr,
    project_union_targets,
    union_proj_exprs,
    widened_union_cols,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from splink import Linker

type _Rule = str | _c.BlockingRuleCreator
type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection
logger = logging.getLogger(__name__)
SPLINK_BLOCKING_ANALYSIS_LOCK = _c.SPLINK_BLOCKING_ANALYSIS_LOCK
PROB_EPSILON: float = 1e-6
_ID_SKIP = {"unique_id", "id", "cluster_id", "source_dataset", "source", "created_at", "updated_at"}


def _build_ba_brs(engine_sqls: Sequence[Any]) -> list[Any]:
    brs: list[Any] = []
    for r in engine_sqls:
        if r and (not isinstance(r, str) or r.strip()):
            b = _build_blocking_rule_creator(r)
            brs.extend(b if isinstance(b, list) else [b])
    return brs


def _register_ba_sdfs(raw: Any, api: DuckDBAPI, use_t: list[str], kw: Mapping[str, Any]) -> tuple[list[Any], str]:
    tok, t_desc = uuid.uuid4().hex[:8], {t: describe_cols_types(raw, t) for t in use_t}
    cfg = kw.get("cfg") if isinstance(kw.get("cfg"), Mapping) else None
    uid_col = str(
        kw.get("unique_id_col") or (resolve_unique_id_col(raw, use_t[0], cfg) if cfg is not None else "unique_id")
    )
    t_col_sets = [{c.lower() for c, _ in t_desc[t]} for t in use_t]
    synth_uid = uid_col.lower() == "__fuse_uid" or not all(uid_col.lower() in cs for cs in t_col_sets)
    eff_in = "__fuse_uid" if synth_uid else uid_col
    if len(use_t) > 1 or synth_uid:
        rels, union_cols = project_union_targets(raw, {t: t for t in use_t}, t_desc, synth_uid=synth_uid)
        eff_uid = "__fuse_uid" if synth_uid else union_cols[eff_in.lower()][0]
        return [
            api.register(rels[t], dataset_display_name=t, table_name=f"_fuse_ba_{i}_{tok}") for i, t in enumerate(use_t)
        ], eff_uid
    eff_uid = next((c for c, _ in t_desc[use_t[0]] if c.lower() == eff_in.lower()), eff_in)
    return [
        api.register(raw.table(t), dataset_display_name=t, table_name=f"_fuse_ba_{i}_{tok}")
        for i, t in enumerate(use_t)
    ], eff_uid


@contextlib.contextmanager
def _splink_blocking_sdfs(
    con: object, tables: list[str], engine_sqls: Sequence[Any], kw: Mapping[str, Any]
) -> Iterator[tuple[list[Any], _Rec] | None]:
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
        ak: _Rec = {
            "blocking_rules": brs,
            "link_type": lt,
            "unique_id_column_name": eff_uid,
            "record_sample_proportion": float(kw.get("record_sample_proportion", 1.0)),
        }
        yield sdfs, ak
    finally:
        with contextlib.suppress(Exception):
            raw.unregister("result_df")
        drop_rel(raw, "result_df")
        _c.drop_sdfs(*sdfs, force=True)
        _c.drop_created_tables(raw, api)


def count_splink_comparisons_from_blocking_rules(
    con: object, tables: list[str], engine_sqls: Sequence[Any], **kw: Any
) -> list[_Rec]:
    with _splink_blocking_sdfs(con, tables, engine_sqls, kw) as ctx:
        if ctx is None:
            return []
        sdfs, ak = ctx
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            return cast(
                "list[_Rec]", ba.count_comparisons_from_blocking_rules(sdfs if len(sdfs) > 1 else sdfs[0], **ak)
            )


def _rewrite_col_for_table(col: exp.Column, t_cols: set[str], t_idx: int, multi: bool) -> bool:
    tbl = (col.table or "").lower()
    name = col.name.lower()
    if multi and ((tbl in ("l", "left") and t_idx != 0) or (tbl in ("r", "right") and t_idx != 1)):
        return False
    if not tbl and name not in t_cols and name.endswith(("_l", "_r")):
        if multi and ((name.endswith("_l") and t_idx != 0) or (name.endswith("_r") and t_idx != 1)):
            return False
        name = name[:-2]
        col.set("this", exp.to_identifier(col.name[:-2]))
    col.set("table", None)
    return name in t_cols


def _format_table_where(where_sql: str, t_cols: set[str], t_idx: int, multi: bool) -> str:
    if not where_sql or not where_sql.strip():
        return "1=1"
    try:
        parsed = sqlglot.parse_one(where_sql, read="duckdb")
    except Exception:
        return where_sql
    conjs = list(parsed.flatten()) if isinstance(parsed, exp.And) else [parsed]
    kept: list[str] = []
    for c in conjs:
        c_copy = c.copy()
        if all(_rewrite_col_for_table(col, t_cols, t_idx, multi) for col in c_copy.find_all(exp.Column)):
            kept.append(c_copy.sql("duckdb"))
    return " AND ".join(kept) if kept else "1=1"


def _exploded_query_sql(q: str, arr_cols: Sequence[str], all_cols: Sequence[str]) -> str:
    if not arr_cols:
        return f"({q})"
    arr_low = {c.lower() for c in arr_cols}
    proj = ", ".join(
        f"unnest({escape_identifier(c)}) AS {escape_identifier(c)}" if c.lower() in arr_low else escape_identifier(c)
        for c in all_cols
    )
    return f"(SELECT {proj} FROM ({q}))"  # noqa: S608


def _multi_link_asymmetric_sql(
    ordered: Sequence[tuple[str, str]],
    ejc: Sequence[tuple[str, str]],
    arr_cols: Sequence[str],
    all_cols: Sequence[str],
    n_largest: int,
) -> str:
    n_k = len(ejc)
    key_names = ", ".join(f"key_{k}" for k in range(n_k))
    not_null = " AND ".join(f"key_{k} IS NOT NULL" for k in range(n_k))
    l_ctes: list[str] = []
    r_ctes: list[str] = []
    for idx, (_, q) in enumerate(ordered):
        base_q = _exploded_query_sql(q, arr_cols, all_cols)
        if idx < len(ordered) - 1:
            l_proj = ", ".join(f"({le}) AS key_{k}" for k, (le, _) in enumerate(ejc))
            l_ctes.append(
                f"SELECT {idx} AS src_idx, {key_names}, COUNT(*)::HUGEINT AS c_l FROM (SELECT {l_proj} FROM {base_q}) WHERE {not_null} GROUP BY {key_names}"  # noqa: S608
            )
        if idx > 0:
            r_proj = ", ".join(f"({re_}) AS key_{k}" for k, (_, re_) in enumerate(ejc))
            r_ctes.append(
                f"SELECT {idx} AS src_idx, {key_names}, COUNT(*)::HUGEINT AS c_r FROM (SELECT {r_proj} FROM {base_q}) WHERE {not_null} GROUP BY {key_names}"  # noqa: S608
            )
    l_keys = ", ".join(f"l.key_{k} AS key_{k}" for k in range(n_k))
    c_keys = ", ".join(f"c.key_{k} AS key_{k}" for k in range(n_k))
    join_lr = " AND ".join(f"l.key_{k} = r.key_{k}" for k in range(n_k))
    join_cr = " AND ".join(f"c.key_{k} = r.key_{k}" for k in range(n_k))
    return (
        f"WITH l_side AS ({' UNION ALL '.join(l_ctes)}), "  # noqa: S608
        f"r_side AS ({' UNION ALL '.join(r_ctes)}), "
        f"pairs AS (SELECT {l_keys}, l.src_idx AS li, r.src_idx AS ri, l.c_l, r.c_r, (l.c_l * r.c_r) AS n_cmp FROM l_side l JOIN r_side r ON {join_lr} AND l.src_idx < r.src_idx), "
        f"cmp_agg AS (SELECT {key_names}, SUM(n_cmp) AS tot_cmp FROM pairs GROUP BY {key_names}), "
        f"part_src AS ("
        f"SELECT {key_names}, li AS si, MAX(c_l) AS c FROM pairs GROUP BY {key_names}, li "
        f"UNION ALL SELECT {key_names}, ri AS si, MAX(c_r) AS c FROM pairs GROUP BY {key_names}, ri"
        f"), "
        f"rec_agg AS (SELECT {key_names}, CAST(SUM(c) AS BIGINT) AS total_c FROM (SELECT {key_names}, si, MAX(c) AS c FROM part_src GROUP BY {key_names}, si) GROUP BY {key_names}) "
        f"SELECT {c_keys}, r.total_c FROM cmp_agg c JOIN rec_agg r ON {join_cr} ORDER BY c.tot_cmp DESC, r.total_c DESC LIMIT {int(n_largest)}"
    )


def _n_largest_blocks_multi_link(
    raw: Any,
    tbls: Sequence[str],
    queries: Sequence[str],
    all_cols: Sequence[str],
    engine_sql: str,
    n_largest: int,
    arrays_to_explode: Any,
) -> list[tuple[str, int]]:
    brc = create_custom_blocking_rule(engine_sql, arrays_to_explode=arrays_to_explode)
    br = brc.get_blocking_rule("duckdb")
    ejc = [(str(le), str(re_)) for le, re_ in (getattr(br, "_equi_join_conditions", None) or ())]
    if not ejc:
        return []
    inferred_arr = getattr(br, "array_columns_to_explode", None) or getattr(brc, "arrays_to_explode", None)
    arr_cols = validate_arrays_to_explode(arrays_to_explode if arrays_to_explode is not None else inferred_arr) or []
    if any(le.strip() != re_.strip() for le, re_ in ejc):
        ordered = sorted(zip(tbls, queries, strict=True), key=lambda x: x[0])
        agg_sql = _multi_link_asymmetric_sql(ordered, ejc, arr_cols, all_cols, n_largest)
    else:
        key_names = ", ".join(f"key_{k}" for k in range(len(ejc)))
        not_null = " AND ".join(f"key_{k} IS NOT NULL" for k in range(len(ejc)))
        src_ctes: list[str] = []
        for idx, q in enumerate(queries):
            base_q = _exploded_query_sql(q, arr_cols, all_cols)
            key_exprs = ", ".join(f"({le}) AS key_{k}" for k, (le, _) in enumerate(ejc))
            src_ctes.append(
                f"SELECT {idx} AS __src_idx, {key_names}, COUNT(*)::HUGEINT AS c FROM (SELECT {key_exprs} FROM {base_q}) WHERE {not_null} GROUP BY {key_names}"  # noqa: S608
            )
        agg_sql = (
            f"WITH per_src AS ({' UNION ALL '.join(src_ctes)}) "  # noqa: S608
            f"SELECT {key_names}, CAST(SUM(c) AS BIGINT) AS total_c "
            f"FROM per_src GROUP BY {key_names} HAVING COUNT(*) >= 2 "
            f"ORDER BY ((SUM(c) * SUM(c) - SUM(c * c)) // 2) DESC, total_c DESC LIMIT {int(n_largest)}"
        )
    rows = raw.execute(agg_sql).fetchall()
    return [
        (ks, int(row[len(ejc)]))
        for row in rows
        if (ks := " - ".join(str(v) for v in row[: len(ejc)])) not in ("None", "NULL", "null", "")
    ]


def compute_splink_n_largest_blocks(
    con: object, table_name: str | Sequence[str], engine_sql: str, where_valid: str, n_keys: int, **kw: Any
) -> list[tuple[str, int]]:
    raw: Any = getattr(con, "_raw", con)
    api = DuckDBAPI(connection=raw)
    n_largest = int(kw.get("n_largest", 10))
    lt = normalize_link_mode(kw.get("link_type"), default="link_and_dedupe")
    tbls = [table_name] if isinstance(table_name, str) else list(table_name)
    t_desc = {t: describe_cols_types(raw, t) for t in tbls}
    union_cols = widened_union_cols(raw, tbls, t_desc)
    multi = len(tbls) > 1
    queries: list[str] = []
    for i, t in enumerate(tbls):
        t_cols = {cname.lower() for cname, _ in t_desc[t]}
        w_t = _format_table_where(where_valid, t_cols, i, multi)
        proj = union_proj_exprs(union_cols, t_desc[t])
        queries.append(f"SELECT {', '.join(proj)} FROM {escape_identifier(t)} WHERE {w_t}")  # noqa: S608
    if lt in ("link", "link_only") and len(tbls) >= 3:
        all_cols = [cname for cname, _ in union_cols.values()]
        return _n_largest_blocks_multi_link(
            raw, tbls, queries, all_cols, engine_sql, n_largest, kw.get("arrays_to_explode")
        )
    two_link = lt in ("link", "link_only") and len(tbls) == 2
    tok = uuid.uuid4().hex[:8]
    sdfs = (
        [
            api.register(raw.sql(q), dataset_display_name=t, table_name=f"_fuse_sk_{i}_{tok}")
            for i, (t, q) in enumerate(zip(tbls, queries, strict=True))
        ]
        if two_link
        else [api.register(raw.sql(" UNION ALL ".join(queries)), table_name=f"_fuse_sk_{tok}")]
    )
    bsdf = None
    try:
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            br = create_custom_blocking_rule(engine_sql, arrays_to_explode=kw.get("arrays_to_explode"))
            bsdf = ba.n_largest_blocks(
                sdfs if two_link else sdfs[0],
                blocking_rule=br,
                link_type="link_only" if two_link else "dedupe_only",
                n_largest=n_largest,
            )
            rows = bsdf.as_record_list()
        if not rows:
            return []
        kcols = [f"key_{i}" for i in range(n_keys) if f"key_{i}" in rows[0]] or [
            k for k in rows[0] if k.startswith("key_")
        ]
        return [
            (ks, int(r["count_l"]) + int(r["count_r"]) if two_link else max(int(r["count_l"]), int(r["count_r"])))
            for r in rows
            if (ks := " - ".join(str(r[k]) for k in kcols)) not in ("None", "NULL", "null", "")
        ]
    finally:
        _c.drop_sdfs(bsdf, *sdfs, force=True)
        _c.drop_created_tables(raw, api)


def _is_finite_num(val: Any) -> TypeGuard[int | float]:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _clamp(val: float) -> float:
    if not _is_finite_num(val):
        raise ValueError(f"Probability must be a finite float, got {val!r}")
    return max(PROB_EPSILON, min(1.0 - PROB_EPSILON, float(val)))


def _is_fixed_m(lv: Any) -> bool:
    return (
        bool(lv.get("fix_m_probability", False))
        if isinstance(lv, Mapping)
        else bool(getattr(lv, "_fix_m_probability", False))
    )


def _raw_level_m(lv: Any) -> Any:
    if isinstance(lv, Mapping):
        return lv.get("m_probability")
    raw = getattr(lv, "_m_probability", None)
    if raw is not None:
        return raw
    if isinstance(d := getattr(lv, "_comparison_level_dict", None), Mapping) and "m_probability" in d:
        return d["m_probability"]
    return _c.safe_level_probabilities(lv, raw=False)[0]


def _parse_fixed_values(fixed_lvs: Sequence[Any], total_levels: int, cname: str) -> list[tuple[Any, float]]:
    hi = (1.0 - PROB_EPSILON) if total_levels >= 2 else (1.0 + 1e-9)
    out: list[tuple[Any, float]] = []
    for lv in fixed_lvs:
        val = _raw_level_m(lv)
        if not _is_finite_num(val) or not (PROB_EPSILON <= float(val) <= hi):
            raise ValueError(
                f"Fixed m probabilities for comparison '{cname}' must be finite numbers in [{PROB_EPSILON}, {1.0 - PROB_EPSILON}]."
            )
        out.append((lv, float(val)))
    return out


def _validate_fixed_levels(nn: Sequence[Any], cname: str) -> tuple[list[tuple[Any, float]], list[Any], float]:
    fixed_lvs = [lv for lv in nn if _is_fixed_m(lv)]
    unfixed = [lv for lv in nn if not _is_fixed_m(lv)]
    if not fixed_lvs:
        return [], unfixed, 0.0
    fixed = _parse_fixed_values(fixed_lvs, len(nn), cname)
    mass = sum(p for _, p in fixed)
    if mass > 1.0 + 1e-9:
        raise ValueError(f"Fixed m probabilities for comparison '{cname}' sum to {mass:.6f}, exceeding 1.0.")
    if not unfixed and abs(mass - 1.0) > 1e-9:
        raise ValueError(
            f"Fixed m probabilities for comparison '{cname}' cover all levels and must sum to 1.0 (got {mass:.6f})."
        )
    if unfixed and mass > 1.0 - len(unfixed) * PROB_EPSILON + 1e-12:
        raise ValueError(
            f"Fixed m probabilities for comparison '{cname}' leave insufficient residual mass for {len(unfixed)} unfixed level(s)."
        )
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


def _any_prob_out_of_bounds(fvals: Sequence[float]) -> bool:
    return any(f < PROB_EPSILON or f > 1.0 - PROB_EPSILON for f in fvals)


def _needs_simplex_project(fvals: Sequence[float], total_mass: float, *, all_finite: bool, force_simplex: bool) -> bool:
    if not all_finite or _any_prob_out_of_bounds(fvals):
        return True
    if abs(sum(fvals) - total_mass) <= 1e-12:
        return False
    return force_simplex or any(f <= PROB_EPSILON or f >= 1.0 - PROB_EPSILON for f in fvals)


def _project_level_probs(
    targets: Sequence[dict[str, Any]], key: str, total_mass: float, *, force_simplex: bool = False
) -> None:
    if not targets:
        return
    raw = [lv.get(key) for lv in targets]
    fvals = [float(v) for v in raw if _is_finite_num(v)]
    if not fvals:
        return
    all_finite = len(fvals) == len(raw)
    if not _needs_simplex_project(fvals, total_mass, all_finite=all_finite, force_simplex=force_simplex):
        return
    if not force_simplex and all_finite and abs(sum(fvals) - total_mass) > 1e-3:
        for lv, f in zip(targets, fvals, strict=True):
            lv[key] = _clamp(f)
        return
    vals = [float(v) if _is_finite_num(v) else 0.0 for v in raw]
    for lv, prob in zip(
        targets, _project_bounded_simplex(vals, max(len(targets) * PROB_EPSILON, total_mass)), strict=True
    ):
        lv[key] = prob


def _clamp_u_levels(nn: list[dict[str, Any]]) -> None:
    fixed_u = [lv for lv in nn if bool(lv.get("fix_u_probability", False))]
    if not fixed_u:
        _project_level_probs(nn, "u_probability", 1.0)
        return
    fixed_mass = 0.0
    for lv in fixed_u:
        if _is_finite_num(u := lv.get("u_probability")):
            clamped = _clamp(float(u))
            lv["u_probability"] = clamped
            fixed_mass += clamped
    unfixed_u = [lv for lv in nn if not bool(lv.get("fix_u_probability", False))]
    _project_level_probs(
        unfixed_u, "u_probability", max(len(unfixed_u) * PROB_EPSILON, 1.0 - fixed_mass), force_simplex=True
    )


def _clamp_comparison_levels(comp: Mapping[str, Any]) -> dict[str, Any]:
    cd = dict(comp)
    if not isinstance(raw_levels := cd.get("comparison_levels"), list):
        return cd
    levels = [dict(lv) if isinstance(lv, Mapping) else lv for lv in raw_levels]
    nn = [lv for lv in levels if isinstance(lv, dict) and not lv.get("is_null_level")]
    _clamp_u_levels(nn)
    if any(_is_fixed_m(lv) for lv in nn):
        _, unfixed, fixed_mass = _validate_fixed_levels(nn, str(cd.get("output_column_name") or ""))
        _project_level_probs(
            unfixed, "m_probability", max(len(unfixed) * PROB_EPSILON, 1.0 - fixed_mass), force_simplex=True
        )
    else:
        _project_level_probs(nn, "m_probability", 1.0)
    cd["comparison_levels"] = levels
    return cd


def clamp_linker_probabilities(linker: Linker) -> Linker:
    raw = _c.linker_settings_dict(linker)
    overrides: dict[str, Any] = {}
    if _is_finite_num(p := raw.get("probability_two_random_records_match")):
        clamped_p = max(1e-9, min(1.0 - 1e-9, float(p)))
        if clamped_p != float(p):
            overrides["probability_two_random_records_match"] = clamped_p
    if isinstance(comps := raw.get("comparisons"), list):
        patched = [_clamp_comparison_levels(c) if isinstance(c, Mapping) else c for c in comps]
        if patched != comps:
            overrides["comparisons"] = patched
    return cast("Linker", _c.clone_linker_with_settings(linker, **overrides)) if overrides else linker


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
    raw_post = [_shrink_level_m(c_k, n_unfixed, nreg, alpha_0) for c_k, nreg in zip(counts, norm_regs, strict=True)]
    for (lv, _, _), prob in zip(unfixed, _project_bounded_simplex(raw_post, residual_mass), strict=True):
        lv["m_probability"] = prob
    cd["comparison_levels"] = levels
    return cd


def estimate_m_from_pairwise_labels(linker: Linker, labels_table_name: str | None = None, **kw: Any) -> Linker:
    alpha_0 = float(kw.get("alpha_0", 20.0))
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


def _resolve_prior_uid(con: _Con, table_name: str, cl: dict[str, str], kw: dict[str, Any]) -> str | None:
    if (
        isinstance(raw_kw := kw.get("unique_id_column_name"), str)
        and raw_kw.strip()
        and (hit := cl.get(raw_kw.strip().lower()))
    ):
        return hit
    if hit := cl.get("unique_id") or cl.get("id"):
        return hit
    cfg = kw.get("cfg") if isinstance(kw.get("cfg"), Mapping) else None
    cand = resolve_unique_id_col(con, table_name, cfg)
    if (cfg is not None or _c.is_id_like_col(cand, allow_row=True)) and (hit := cl.get(cand.lower())):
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
        row = con.execute(f"SELECT count(*) FROM {escape_identifier(target)}").fetchone()  # noqa: S608
        return int(row[0]) if row and row[0] is not None else 0
    row = target.aggregate("count(*)").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _prior_candidate_denom(cnts: Sequence[int], link_type: str) -> int:
    if link_type in ("link", "link_only"):
        return sum(cnts[i] * cnts[j] for i in range(len(cnts)) for j in range(i + 1, len(cnts)))
    tot = sum(cnts)
    return (tot * (tot - 1)) // 2


def _union_dedupe_prior_rel(
    con: _Con, non_empty_map: Mapping[str, Any], t_desc: Mapping[str, list[tuple[str, str]]], skip_src: frozenset[str]
) -> duckdb.DuckDBPyRelation:
    tgt_map, union_cols = project_union_targets(con, non_empty_map, t_desc, synth_uid=True, skip_src_cols=skip_src)
    u_cols_sql = ", ".join(escape_identifier(cn) for cn, _ in union_cols.values())
    tagged = [
        rel.project(
            f"concat('{idx}:', CAST(__fuse_uid AS VARCHAR)) AS __fuse_uid" + (f", {u_cols_sql}" if u_cols_sql else "")
        )
        for idx, rel in enumerate(tgt_map.values())
    ]
    unioned = tagged[0]
    for r in tagged[1:]:
        unioned = unioned.union(r)
    return unioned


def _build_prior_targets(
    con: _Con,
    table_name: str,
    cols: list[str],
    cl: dict[str, str],
    kw: dict[str, Any],
    non_empty_map: Mapping[str, Any],
) -> tuple[str, Any, str]:
    del cols
    uc = _resolve_prior_uid(con, table_name, cl, kw)
    link_type = normalize_link_mode(kw.get("link_type"))
    src_col_low = str(
        kw.get("source_dataset_column_name")
        or (kw.get("cfg") or {}).get("source_dataset_column_name")
        or "source_dataset"
    ).lower()
    skip_src = frozenset({"source_dataset", src_col_low})
    if len(non_empty_map) > 1:
        t_desc = {k: describe_cols_types(con, v) for k, v in non_empty_map.items()}
        if link_type in ("dedupe", "dedupe_only"):
            return (
                "__fuse_uid",
                {"_prior": _union_dedupe_prior_rel(con, non_empty_map, t_desc, skip_src)},
                "dedupe_only",
            )
        if uc is not None and not all(uc.lower() in {c.lower() for c, _ in cs} for cs in t_desc.values()):
            uc = None
        lt = "link_only" if link_type in ("link", "link_only") else link_type
        synth_uid = uc is None
        tgt_map, union_cols = project_union_targets(
            con, non_empty_map, t_desc, synth_uid=synth_uid, skip_src_cols=skip_src
        )
        eff_uc = "__fuse_uid" if synth_uid or uc is None else union_cols[uc.lower()][0]
        return eff_uc, tgt_map, lt
    only_tbl = next(iter(non_empty_map.values())) if len(non_empty_map) == 1 else table_name
    if isinstance(only_tbl, str):
        only_desc = describe_cols_types(con, only_tbl)
        only_cl = {c.lower(): c for c, _ in only_desc}
        if (only_uc := _resolve_prior_uid(con, only_tbl, only_cl, kw)) is not None:
            return only_uc, only_tbl, "dedupe_only"
        proj = ", ".join([deterministic_synth_uid_expr(only_desc), *(escape_identifier(c) for c, _ in only_desc)])
        return "__fuse_uid", {"_prior": con.sql(f"SELECT {proj} FROM {escape_identifier(only_tbl)}")}, "dedupe_only"  # noqa: S608
    rel_desc = describe_cols_types(con, only_tbl)
    rel_proj = ", ".join([deterministic_synth_uid_expr(rel_desc), *(escape_identifier(c) for c, _ in rel_desc)])
    return "__fuse_uid", {"_prior": only_tbl.project(rel_proj)}, "dedupe_only"


def _resolve_prior_rules(cols: list[str], cl: dict[str, str], deterministic_matching_rules: Any) -> list[Any]:
    if (dr := deterministic_matching_rules) is None:
        c = cl.get("surname") or cl.get("email") or next((x for x in cols if x.lower() not in _ID_SKIP), None)
        raw_rules: list[Any] = [f"l.{escape_identifier(c)} = r.{escape_identifier(c)}"] if c else []
    else:
        raw_rules = [dr] if isinstance(dr, (str, _c.BlockingRuleCreator, dict)) else list(dr)
    return [
        x
        for r in raw_rules
        if r and (not isinstance(r, str) or r.strip()) and (b := _build_blocking_rule_creator(r))
        for x in (b if isinstance(b, list) else [b])
    ]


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
        extra = (
            input_tables.values()
            if isinstance(input_tables, dict)
            else (input_tables if isinstance(input_tables, (list, tuple, set)) else ())
        )
        caller_tbls = {table_name, *extra}
        for s in (getattr(lnk, "_input_tables_dict", None) or {}).values():
            if getattr(s, "physical_name", None) not in caller_tbls:
                _c.drop_sdfs(s, force=True)
    _c.drop_created_tables(con, lnk)


def _run_prior_linker_estimate(
    con: _Con, tgt: Any, lt: str, uc: str, rules: list[Any], recall: float, tot: int, rsp: float
) -> tuple[Any, float]:
    lnk = create_splink_linker(
        con, tgt, {"link_type": lt, "unique_id_column_name": uc, "comparisons": []}, validate_settings=False
    )
    try:
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            lnk.training.estimate_probability_two_random_records_match(
                rules, recall=recall, record_sample_proportion=1.0 if tot <= 100_000 else rsp
            )
    except ValueError as ve:
        if "recall must be at least" in str(ve):
            return lnk, 1.0 - 1e-9
        raise
    rp = _c.linker_settings_dict(lnk).get("probability_two_random_records_match")
    return lnk, float(max(1e-9, min(1.0 - 1e-9, float(rp) if _is_finite_num(rp) else 0.0001)))


def estimate_probability_two_random_records_match(
    con: _Con, table_name: str, deterministic_matching_rules: Any = None, recall: float = 1.0, **kw: Any
) -> float:
    rsp = float(kw.get("record_sample_proportion", 1.0))
    input_tables = kw.get("input_tables")
    if not (0.0 < recall <= 1.0) or not (0.0 < rsp <= 1.0):
        raise ValueError(
            f"{'recall' if not (0.0 < recall <= 1.0) else 'record_sample_proportion'} must be in (0.0, 1.0]"
        )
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
