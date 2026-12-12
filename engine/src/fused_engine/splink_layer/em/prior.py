"""Deterministic prior (probability_two_random_records_match) estimation via Splink."""

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import duckdb

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.em.blocking_analysis import SPLINK_BLOCKING_ANALYSIS_LOCK
from fused_engine.splink_layer.em.probabilities import _is_finite_num
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.settings import _build_blocking_rule_creator
from fused_engine.splink_layer.type_align import (
    describe_cols_types,
    deterministic_synth_uid_expr,
    project_union_targets,
)
from fused_engine.sqlutil import drop_rel, escape_identifier, normalize_link_mode, resolve_unique_id_col

if TYPE_CHECKING:
    from collections.abc import Sequence

type _Con = duckdb.DuckDBPyConnection
logger = logging.getLogger(__name__)
_ID_SKIP = {"unique_id", "id", "cluster_id", "source_dataset", "source", "created_at", "updated_at"}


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
    con: _Con, tgt: Any, lt: str, uc: str, rules: list[Any], recall: float, rsp: float
) -> tuple[Any, float]:
    lnk = create_splink_linker(
        con, tgt, {"link_type": lt, "unique_id_column_name": uc, "comparisons": []}, validate_settings=False
    )
    try:
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            lnk.training.estimate_probability_two_random_records_match(
                rules, recall=recall, record_sample_proportion=rsp
            )
    except Exception:
        _c.drop_created_tables(con, lnk)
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
        lnk, est = _run_prior_linker_estimate(con, tgt, lt, uc, rules, recall, rsp)
        return est
    except Exception as exc:
        if isinstance(exc, ValueError) and "recall must be at least" in str(exc):
            raise
        if re.search(r"\b1\s*=\s*0\b", " ".join(getattr(r, "sql_condition", None) or str(r) for r in rules)):
            return 1e-9
        logger.warning("Prior estimation failed: %s; falling back to 0.0001", exc)
        return 0.0001
    finally:
        _cleanup_prior_linker(con, lnk, table_name, input_tables)
