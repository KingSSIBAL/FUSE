"""Fallback Splink settings and prior-only incremental prediction helpers."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, cast

import splink.blocking_rule_library as brl
import splink.comparison_library as cl

from fused_engine import sqlutil as su
from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import drop_temp_views

from .views import _ci_record_val, _is_string_sql_type, _resolve_incremental_link_type

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import duckdb


def _build_fallback_splink_settings(
    union_cols: Mapping[str, tuple[str, str]], unscored: Sequence[dict[str, Any]], *, link_type: str, uid_col: str
) -> dict[str, Any]:
    col_set = set(union_cols)
    active = [
        (cname, ctype)
        for clow, (cname, ctype) in union_cols.items()
        if not (clow.endswith("__clean") and clow.removesuffix("__clean") in col_set)
        and any(_ci_record_val(r, cname) is not None and str(_ci_record_val(r, cname)).strip() != "" for r in unscored)
    ]
    comps: list[dict[str, Any]] = []
    brs: list[Any] = []
    for cname, ctype in active:
        q = su.escape_identifier(cname)
        if _is_string_sql_type(ctype):
            cmp_obj: Any = cl.JaroWinklerAtThresholds(cname, [0.88]).get_comparison("duckdb")
            comps.append(cast("dict[str, Any]", cmp_obj.as_dict()))
            brs.append(
                brl.CustomRule(
                    f"substr(LOWER(NULLIF(TRIM(CAST(l.{q} AS VARCHAR)), '')), 1, 3) = substr(LOWER(NULLIF(TRIM(CAST(r.{q} AS VARCHAR)), '')), 1, 3)"
                )
            )
        else:
            cmp_obj_ex: Any = cl.ExactMatch(cname).get_comparison("duckdb")
            comps.append(cast("dict[str, Any]", cmp_obj_ex.as_dict()))
            brs.append(brl.block_on(cname))
    return {
        "link_type": link_type,
        "unique_id_column_name": uid_col,
        "probability_two_random_records_match": 0.01,
        "comparisons": comps,
        "blocking_rules_to_generate_predictions": brs,
        "retain_matching_columns": False,
        "retain_intermediate_calculation_columns": False,
    }


def _prepare_linker_settings(
    loaded: dict[str, Any] | None,
    union_cols: Mapping[str, tuple[str, str]],
    unscored: Sequence[dict[str, Any]],
    cfg: Mapping[str, Any] | None,
    *,
    is_ms: bool,
    n_ex: int,
    uid_col: str,
) -> dict[str, Any] | None:
    eff_lt = _resolve_incremental_link_type(loaded, cfg, is_ms=is_ms, n_tables=n_ex)
    if loaded is None:
        fb = _build_fallback_splink_settings(union_cols, unscored, link_type=eff_lt, uid_col=uid_col)
        return fb if fb["comparisons"] else None
    brs = list(loaded.get("blocking_rules_to_generate_predictions") or ()) or list((cfg or {}).get("blocking") or ())
    if not brs:
        col_set = set(union_cols)
        brs = [
            brl.block_on(cname)
            for clow, (cname, _) in union_cols.items()
            if not (clow.endswith("__clean") and clow.removesuffix("__clean") in col_set)
        ][:5]
    return {
        **loaded,
        "link_type": eff_lt,
        "unique_id_column_name": uid_col,
        "blocking_rules_to_generate_predictions": brs,
        "retain_matching_columns": False,
        "retain_intermediate_calculation_columns": False,
    }


def _materialize_keyed_prior_table(con: duckdb.DuckDBPyConnection, src_tbl: str, tok: str, tag: str) -> str:
    ktbl = f"_fused_inc_pk_{tag}_{tok}"
    cols = [c for c in su.describe_cols(con, src_tbl) if c.lower() != "__fuse_prior_uid"]
    sel = ", ".join(su.escape_identifier(c) for c in cols)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(ktbl)} AS "  # noqa: S608
        f"SELECT {sel}, CAST(ROW_NUMBER() OVER () AS VARCHAR) AS __fuse_prior_uid FROM {su.escape_identifier(src_tbl)}"
    )
    return ktbl


def _block_and_score_prior_inc(
    con: duckdb.DuckDBPyConnection,
    eff_lnk: Any,
    inputs: Mapping[str, str],
    sdict: Mapping[str, Any],
    l_tbl: str,
    r_tbl: str,
    uc: str,
    mw: float,
    mp: float,
    *,
    between: bool,
    link_only: bool,
) -> Any:
    tok = uuid.uuid4().hex[:8]
    l_keyed = _materialize_keyed_prior_table(con, l_tbl, tok, "l")
    r_keyed = _materialize_keyed_prior_table(con, r_tbl, tok, "r") if between else l_keyed
    keyed_inputs = {"a_ex": l_keyed, "b_delta": r_keyed} if between else {next(iter(inputs), "delta"): l_keyed}
    base = {k: v for k, v in sdict.items() if k not in ("source_dataset_column_name", "unique_id_column_name")}
    sc_extra = (
        {
            "link_type": "link_only",
            "source_dataset_column_name": "__fuse_inc_src",
            "unique_id_column_name": "__fuse_prior_uid",
        }
        if between
        else {"link_type": "dedupe_only", "unique_id_column_name": "__fuse_prior_uid"}
    )
    lnk = create_splink_linker(con, keyed_inputs, {**base, **sc_extra}, validate_settings=False)
    bdf: Any = None
    try:
        bdf = lnk.inference.compute_blocked_pairs_for_predict_chunk((1, 1), (1, 1))
        q_uc, b_q, l_q, r_q = (
            su.escape_identifier(uc),
            su.escape_identifier(bdf.physical_name),
            su.escape_identifier(l_keyed),
            su.escape_identifier(r_keyed),
        )
        sl_e = (
            "l.source_dataset"
            if "source_dataset" in {c.lower() for c in su.describe_cols(con, l_keyed)}
            else "NULL::VARCHAR"
        )
        sr_e = (
            "r.source_dataset"
            if "source_dataset" in {c.lower() for c in su.describe_cols(con, r_keyed)}
            else "NULL::VARCHAR"
        )
        jl = "concat('a_ex-__-', l.__fuse_prior_uid)" if between else "l.__fuse_prior_uid"
        jr = "concat('b_delta-__-', r.__fuse_prior_uid)" if between else "r.__fuse_prior_uid"
        where_s = (
            f" WHERE COALESCE(CAST({sl_e} AS VARCHAR), '') != COALESCE(CAST({sr_e} AS VARCHAR), '')"
            if link_only
            else ""
        )
        pt = f"__splink__inc_pr_{tok}"
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(pt)} AS "  # noqa: S608
            f"SELECT CAST({mw} AS DOUBLE) AS match_weight, CAST({mp} AS DOUBLE) AS match_probability, "
            f"l.{q_uc} AS {su.escape_identifier(f'{uc}_l')}, r.{q_uc} AS {su.escape_identifier(f'{uc}_r')}, "
            f"{sl_e} AS source_dataset_l, {sr_e} AS source_dataset_r, b.match_key "
            f"FROM {b_q} b JOIN {l_q} l ON {jl} = CAST(b.join_key_l AS VARCHAR) JOIN {r_q} r ON {jr} = CAST(b.join_key_r AS VARCHAR){where_s}"
        )
        if isinstance(ct := getattr(eff_lnk._db_api, "_created_tables", None), set):
            ct.add(pt)
        return eff_lnk._table_to_splink_dataframe("__splink__df_predict", pt)
    finally:
        _c.drop_sdfs(bdf, *(getattr(lnk, "_input_tables_dict", None) or {}).values(), force=True, evict_linker=lnk)
        _c.drop_created_tables(con, lnk)
        su.drop_rel(con, l_keyed)
        if r_keyed != l_keyed:
            su.drop_rel(con, r_keyed)


def _run_prior_only_incremental_predict(
    eff_lnk: Any, ex_sdfs: list[Any], new_sdf: Any, n_unscored: int, threshold_weight: float | None
) -> tuple[Any, Any]:
    mw, mp = _c.linker_prior_mw_mp(eff_lnk)
    if (threshold_weight is not None and mw < threshold_weight) or (con := _c.get_linker_duckdb_con(eff_lnk)) is None:
        return None, None
    sdict = {k: v for k, v in _c.linker_settings_dict(eff_lnk).items() if not str(k).startswith("__fuse_")}
    uc, link_only = str(sdict.get("unique_id_column_name") or "unique_id"), sdict.get("link_type") == "link_only"
    within_sdf = (
        _block_and_score_prior_inc(
            con,
            eff_lnk,
            {"delta": new_sdf.physical_name},
            sdict,
            new_sdf.physical_name,
            new_sdf.physical_name,
            uc,
            mw,
            mp,
            between=False,
            link_only=link_only,
        )
        if n_unscored >= 2
        else None
    )
    between_sdf: Any = None
    if ex_sdfs:
        ex_tmp = f"_fused_inc_expr_{uuid.uuid4().hex[:8]}"
        try:
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(ex_tmp)} AS {' UNION ALL '.join(su.project_select_sql(con, s.physical_name) for s in ex_sdfs)}"
            )
            between_sdf = _block_and_score_prior_inc(
                con,
                eff_lnk,
                {"a_ex": ex_tmp, "b_delta": new_sdf.physical_name},
                sdict,
                ex_tmp,
                new_sdf.physical_name,
                uc,
                mw,
                mp,
                between=True,
                link_only=link_only,
            )
        finally:
            drop_temp_views(con, [ex_tmp])
    return within_sdf, between_sdf
