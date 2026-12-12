"""Training rule coverage, validation, and term-frequency column override helpers."""

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from sqlglot import exp

from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.splink_layer._compat import linker_tf_column_names

from .model_registry import _is_cancelled_error, _tr_pkg

if TYPE_CHECKING:
    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)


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


def _synthesize_fallback_em_rule(others: Sequence[str]) -> str:
    q0 = others[0].replace('"', '""')
    if len(others) >= 2:
        q1 = others[1].replace('"', '""')
        return f'l."{q0}" = r."{q0}" AND l."{q1}" = r."{q1}"'
    return f'l."{q0}" = r."{q0}"'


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
        elif (others := [c for c in all_cols if c.lower() not in {x.lower() for x in cs}]) and (
            rule := _synthesize_fallback_em_rule(others)
        ) not in out:
            out.append(rule)
    return out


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
