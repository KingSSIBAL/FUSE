"""Splink 5 SettingsCreator compilation and dialect validation."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from splink import SettingsCreator

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.settings.blocking import _build_blocking_rule_creator, _g, _nd
from fused_engine.splink_layer.settings.comparisons import build_splink_comparison
from fused_engine.splink_layer.settings.levels import (
    _build_custom_comparison_from_levels,
    _validate_cmp_dict,
    _validate_open_unit_prob,
)
from fused_engine.sqlutil import SAFE_IDENTIFIER_REGEX

LinkTypeLiteral = Literal["dedupe_only", "link_only", "link_and_dedupe"]
_LT_MAP: dict[str, str] = {
    "dedupe": "dedupe_only",
    "dedupe_only": "dedupe_only",
    "link": "link_only",
    "link_only": "link_only",
    "link_and_dedupe": "link_and_dedupe",
    "link_dedupe": "link_and_dedupe",
}
_BR_K = "blocking_rules_to_generate_predictions"
_DEFAULTS: dict[str, Any] = {
    "probability_two_random_records_match": 0.0001,
    "em_convergence": 0.0001,
    "max_iterations": 25,
    "retain_matching_columns": True,
    "retain_intermediate_calculation_columns": False,
    "additional_columns_to_retain": [],
    "unique_id_column_name": "unique_id",
    "source_dataset_column_name": "source_dataset",
    "match_weight_column_prefix": "mw_",
    "term_frequency_adjustment_column_prefix": "tf_",
    "comparison_vector_value_column_prefix": "gamma_",
    "linker_uid": None,
}


def _build_cmp(comp: Any) -> _c.ComparisonCreator | dict[str, Any]:
    if isinstance(comp, _c.ComparisonCreator):
        return comp
    if isinstance(comp, dict) and not isinstance(comp.get("comparison_levels"), list):
        g = comp.get
        ct, cn = (
            g("comparison_type") or g("type") or g("metric") or g("template"),
            g("column_name") or g("col_name") or g("output_column_name") or g("column"),
        )
        if not (ct and cn):
            _validate_cmp_dict(comp)
            return comp
        sk = {
            "comparison_type",
            "type",
            "metric",
            "template",
            "column_name",
            "col_name",
            "output_column_name",
            "column",
        }
        return build_splink_comparison(ct, cn, **{k: v for k, v in comp.items() if k not in sk})
    if isinstance(comp, dict) or hasattr(comp, "comparison_levels"):
        return _build_custom_comparison_from_levels(comp)
    raise TypeError(f"Unsupported comparison specification type: {type(comp)}")


def _coerce_config_mapping(parsed: Any) -> dict[str, Any]:
    if not isinstance(parsed, Mapping):
        raise ValueError("Configuration must deserialize to a mapping")
    return dict(parsed)


def _parse_raw_config(config: Any) -> dict[str, Any]:
    if isinstance(config, Path):
        txt = config.read_text(encoding="utf-8")
        return _coerce_config_mapping(
            yaml.safe_load(txt) if config.suffix.lower() in (".yaml", ".yml") else json.loads(txt)
        )
    if isinstance(config, str):
        s = config.strip()
        return _coerce_config_mapping(json.loads(s) if s.startswith("{") else yaml.safe_load(s))
    if isinstance(config, dict):
        return dict(config)
    if hasattr(config, "model_dump"):
        return dict(config.model_dump())
    raise TypeError(f"Unsupported configuration input type: {type(config)}")


def _compile_blocking_rules(d: dict[str, Any]) -> list[Any]:
    raw_brs = d[_BR_K] if _BR_K in d else (d.get("blocking_rules") if "blocking_rules" in d else d.get("blocking"))
    brs: list[Any] = []
    for r in raw_brs or ():
        if _g(r, "enabled", True) is not False:
            b = _build_blocking_rule_creator(r)
            brs.extend(b) if isinstance(b, list) else brs.append(b)
    return brs


def _validate_em_params(raw_emc: Any, raw_mi: Any) -> tuple[float, int]:
    if (
        isinstance(raw_emc, bool)
        or not isinstance(raw_emc, (int, float))
        or not math.isfinite(emc := float(raw_emc))
        or emc <= 0.0
    ):
        raise ValueError("em_convergence must be a positive finite number")
    if isinstance(raw_mi, bool) or not isinstance(raw_mi, int) or raw_mi <= 0:
        raise ValueError("max_iterations must be a positive integer")
    return emc, raw_mi


def _resolve_compile_kwargs(d: dict[str, Any]) -> dict[str, Any]:
    kw: dict[str, Any] = {k: d.get(k, v) if d.get(k) is not None else v for k, v in _DEFAULTS.items()}
    if "linker_uid" in d:
        kw["linker_uid"] = d["linker_uid"]
    for fn in ("unique_id_column_name", "source_dataset_column_name"):
        raw_cid = kw[fn]
        if not isinstance(raw_cid, str) or not (cid := raw_cid.strip()) or not SAFE_IDENTIFIER_REGEX.fullmatch(cid):
            raise ValueError(f"'{raw_cid}' is not a valid identifier")
        kw[fn] = cid
    pr = _validate_open_unit_prob(kw["probability_two_random_records_match"], "probability_two_random_records_match")
    kw["probability_two_random_records_match"] = max(1e-9, min(1.0 - 1e-9, pr))
    kw["em_convergence"], kw["max_iterations"] = _validate_em_params(kw["em_convergence"], kw["max_iterations"])
    kw[_BR_K] = _compile_blocking_rules(d)
    return kw


def compile_settings(
    config: Any, sql_dialect: Any = "duckdb", *, allow_empty_comparisons: bool = False
) -> SettingsCreator:
    ds = _nd(sql_dialect)
    d = _parse_raw_config(config)
    rlt = d.get("link_type") if "link_type" in d else d.get("link_mode", "dedupe_only")
    if not isinstance(rlt, str) or (lt := _LT_MAP.get(rlt.strip().lower())) is None:
        raise ValueError(f"Invalid link_type '{rlt}'")
    comps = list(d.get("comparisons") or ())
    if not comps and not allow_empty_comparisons:
        raise ValueError("At least one comparison is required")
    kw = _resolve_compile_kwargs(d)
    sc = SettingsCreator(link_type=cast("LinkTypeLiteral", lt), comparisons=[_build_cmp(c) for c in comps], **kw)
    try:
        sc.get_settings(ds)
    except Exception as exc:
        raise ValueError(f"Settings failed dialect validation for '{ds}': {exc}") from exc
    return sc


def compile_settings_dict(config: Any, sql_dialect: Any = "duckdb") -> dict[str, Any]:
    return compile_settings(config, sql_dialect=(ds := _nd(sql_dialect))).create_settings_dict(ds)
