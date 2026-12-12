"""Built-in comparison templates catalog using Splink 5 comparison_library and sentinel hoisting."""

from __future__ import annotations

import re
from typing import Any

import splink.comparison_library as cl

from fused_engine.normalize.org_signature import build_org_simhash_branch_comparison
from fused_engine.schemas import ComparisonConfig, ComparisonLevel, ComparisonTemplate
from fused_engine.splink_layer.settings import normalize_custom_level_sql
from fused_engine.sqlutil import unquote_identifier

_SENTINEL_CALL_RE = re.compile(
    r'\b(jaro_winkler_similarity|jaro_similarity|damerau_levenshtein|levenshtein|jaccard)\s*\(\s*(CAST\(\s*"((?:[^"]|"")+)_l"\s+AS\s+(?:VARCHAR|TEXT)\s*\)|"((?:[^"]|"")+)_l")\s*,\s*(CAST\(\s*"(?:\3|\4)_r"\s+AS\s+(?:VARCHAR|TEXT)\s*\)|"(?:\3|\4)_r")\s*\)',
    re.IGNORECASE,
)
_JACCARD_SENTINEL_RE = re.compile(
    r'\bjaccard\s*\(\s*(CAST\(\s*"((?:[^"]|"")+)_l"\s+AS\s+(?:VARCHAR|TEXT)\s*\)|"((?:[^"]|"")+)_l")\s*,\s*(CAST\(\s*"(?:\2|\3)_r"\s+AS\s+(?:VARCHAR|TEXT)\s*\)|"(?:\2|\3)_r")\s*\)\s*=\s*-100',
    re.IGNORECASE,
)


def _strip_jaccard_sentinel(sql: str) -> str:
    cleaned = _JACCARD_SENTINEL_RE.sub("", sql)
    cleaned = re.sub(r"(?:\s*\bOR\b\s*){2,}", " OR ", cleaned, flags=re.IGNORECASE)
    return re.sub(r"^\s*\bOR\b\s*|\s*\bOR\b\s*$", "", cleaned, flags=re.IGNORECASE).strip()


def _sentinel_pred_for_match(match: re.Match[str]) -> str:
    fn = match.group(1).lower()
    sc = match.group(3) or match.group(4)
    al = match.group(2)
    ar = match.group(5)
    if fn == "jaccard":
        return f'"{sc}_l" IS NULL OR "{sc}_r" IS NULL OR length({al}) = 0 OR length({ar}) = 0'
    return f"{fn}({al}, {ar}) = -100 OR length({al}) = 0 OR length({ar}) = 0"


def _extract_sentinel_predicates(sql_conditions: list[str]) -> list[str]:
    seen: list[str] = []
    for cond in sql_conditions:
        for match in _SENTINEL_CALL_RE.finditer(cond):
            pred = _sentinel_pred_for_match(match)
            if pred not in seen:
                seen.append(pred)
    return seen


def _build_level_model(raw: dict[str, Any], sql_cond: str) -> ComparisonLevel:
    lbl_charts = str(raw.get("label_for_charts") or raw.get("label") or "")
    lbl = str(raw.get("label") or lbl_charts)
    raw_tf_col = raw.get("tf_adjustment_column")
    tf_col = unquote_identifier(raw_tf_col) if isinstance(raw_tf_col, str) and raw_tf_col else None
    return ComparisonLevel(
        sql_condition=sql_cond,
        label=lbl,
        label_for_charts=lbl_charts,
        is_null_level=bool(raw.get("is_null_level", False)),
        tf_adjustment=bool(raw.get("tf_adjustment") or tf_col),
        tf_adjustment_column=tf_col,
        tf_adjustment_weight=float(raw["tf_adjustment_weight"])
        if raw.get("tf_adjustment_weight") is not None
        else None,
        tf_minimum_u_value=float(raw["tf_minimum_u_value"]) if raw.get("tf_minimum_u_value") is not None else None,
        disable_tf_exact_match_detection=bool(raw.get("disable_tf_exact_match_detection", False)),
        m_probability=float(raw["m_probability"]) if raw.get("m_probability") is not None else None,
        u_probability=float(raw["u_probability"]) if raw.get("u_probability") is not None else None,
        fix_m_probability=bool(raw.get("fix_m_probability", False)),
        fix_u_probability=bool(raw.get("fix_u_probability", False)),
    )


def _hoist_into_null_sql(raw_null: str, sentinels: list[str]) -> str:
    base_null = _strip_jaccard_sentinel(raw_null)
    missing = [s for s in sentinels if s.lower() not in base_null.lower()]
    if not missing:
        return base_null
    wrapped_base = f"({base_null})" if " and " in base_null.lower() else base_null
    keep_base = bool(wrapped_base) and not any(wrapped_base.lower() in m.lower() for m in missing)
    return " OR ".join([*missing, wrapped_base] if keep_base else missing)


def hoist_sentinel_null_level(comp_dict: dict[str, Any]) -> ComparisonConfig:
    raw_levels = [dict(lv) for lv in (comp_dict.get("comparison_levels") or ()) if isinstance(lv, dict)]
    norm_sqls = [normalize_custom_level_sql(str(lv.get("sql_condition") or "")) for lv in raw_levels]
    middle_sqls = [
        sql for lv, sql in zip(raw_levels, norm_sqls, strict=True) if not lv.get("is_null_level") and sql != "ELSE"
    ]
    sentinels = _extract_sentinel_predicates(middle_sqls)
    for idx, lv in enumerate(raw_levels):
        if lv.get("is_null_level"):
            norm_sqls[idx] = _hoist_into_null_sql(norm_sqls[idx], sentinels)
    levels = [_build_level_model(lv, sql) for lv, sql in zip(raw_levels, norm_sqls, strict=True)]
    return ComparisonConfig(
        output_column_name=str(comp_dict.get("output_column_name") or ""),
        comparison_description=str(comp_dict.get("comparison_description") or ""),
        comparison_levels=levels,
    )


def list_builtin_templates() -> list[ComparisonTemplate]:
    person_cmps = [
        hoist_sentinel_null_level(
            cl.ForenameSurnameComparison(
                "first_name", "surname", jaro_winkler_thresholds=[0.92, 0.88]
            ).create_comparison_dict("duckdb")
        ),
        hoist_sentinel_null_level(
            cl.DateOfBirthComparison("dob", input_is_string=True, invalid_dates_as_null=True).create_comparison_dict(
                "duckdb"
            )
        ),
        hoist_sentinel_null_level(cl.EmailComparison("email").create_comparison_dict("duckdb")),
    ]
    company_cmps = [
        hoist_sentinel_null_level(
            cl.JaroWinklerAtThresholds("company_name", [0.92, 0.88]).create_comparison_dict("duckdb")
        ),
        hoist_sentinel_null_level(
            cl.NameComparison("contact_name", jaro_winkler_thresholds=[0.92, 0.88, 0.7]).create_comparison_dict(
                "duckdb"
            )
        ),
        hoist_sentinel_null_level(cl.PostcodeComparison("postcode").create_comparison_dict("duckdb")),
        hoist_sentinel_null_level(
            cl.LevenshteinAtThresholds("registration_number", [1, 2]).create_comparison_dict("duckdb")
        ),
    ]
    org_s2br_cmps = [
        build_org_simhash_branch_comparison("company_name", "company_name_s2br"),
        hoist_sentinel_null_level(cl.PostcodeComparison("postcode").create_comparison_dict("duckdb")),
        hoist_sentinel_null_level(
            cl.LevenshteinAtThresholds("registration_number", [1, 2]).create_comparison_dict("duckdb")
        ),
    ]
    return [
        ComparisonTemplate(
            id="person_template",
            name="Person Demographic Template",
            description="Standard template for matching individuals",
            columns=["first_name", "surname", "dob", "email"],
            comparisons=person_cmps,
        ),
        ComparisonTemplate(
            id="company_template",
            name="Company Matching Template",
            description="Template for corporate entity deduplication",
            columns=["company_name", "contact_name", "postcode", "registration_number"],
            comparisons=company_cmps,
        ),
        ComparisonTemplate(
            id="org_simhash_branch_template",
            name="Org S2_br SimHash + Branch Gate (Opt-In)",
            description=(
                "Multi-token org/company names only — do not use for person names or short prefix memos. "
                "Requires derived company_name_s2br signature column."
            ),
            columns=["company_name", "company_name_s2br", "postcode", "registration_number"],
            comparisons=org_s2br_cmps,
        ),
    ]
