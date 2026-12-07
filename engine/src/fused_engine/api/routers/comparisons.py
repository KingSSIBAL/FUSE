"""Comparisons router: comparison configuration, palette catalog, templates, and Splink 5 compilation."""

from __future__ import annotations

import contextlib
import re
from typing import Any

from fastapi import APIRouter, Depends, status

from fused_engine.api.deps import (
    get_current_store,
    get_optional_store,
    prob,
    read_config_models,
    save_config_models,
    verify_token,
)
from fused_engine.cache import invalidate_cache_sync
from fused_engine.comparisons import list_builtin_templates
from fused_engine.schemas import (
    CoercedJsonValue,
    ComparisonCompileRequest,
    ComparisonConfig,
    ComparisonLevelMeta,
    ComparisonMeta,
    ComparisonPaletteResponse,
    ComparisonTemplate,
)
from fused_engine.schemas.matching_models import ComparisonCompileResponse, SplinkSettingsJsonResponse
from fused_engine.splink_layer.settings import (
    _validate_cmp_dict,
    build_splink_comparison,
    compile_settings_dict,
    is_non_string_col_type,
    normalize_custom_level_sql,
)
from fused_engine.sqlutil import (
    ReadOnlySQLViolationError,
    escape_identifier,
    resolve_input_tables,
    resolve_link_type,
    unquote_identifier,
)
from fused_engine.storage.store import ProjectStore

router = APIRouter(prefix="/comparisons", tags=["Comparisons"], dependencies=[Depends(verify_token)])

_COMPARATOR_SPECS: tuple[tuple[str, str, str, str, dict[str, CoercedJsonValue]], ...] = (
    (
        "ExactMatch",
        "Basic",
        "Exact equality comparison between columns",
        "ExactMatch('first_name')",
        {"term_frequency_adjustments": False},
    ),
    (
        "LevenshteinAtThresholds",
        "String Distance",
        "Levenshtein edit distance thresholds",
        "LevenshteinAtThresholds('surname', [1, 2])",
        {"distance_thresholds": [1, 2]},
    ),
    (
        "DamerauLevenshteinAtThresholds",
        "String Distance",
        "Damerau-Levenshtein distance allowing transpositions",
        "DamerauLevenshteinAtThresholds('postcode', [1])",
        {"distance_thresholds": [1, 2]},
    ),
    (
        "JaroAtThresholds",
        "String Distance",
        "Jaro string similarity thresholds",
        "JaroAtThresholds('city', [0.88, 0.7])",
        {"score_thresholds": [0.9, 0.7]},
    ),
    (
        "JaroWinklerAtThresholds",
        "String Distance",
        "Jaro-Winkler similarity with prefix bonus",
        "JaroWinklerAtThresholds('company_name', [0.92, 0.8])",
        {"score_thresholds": [0.92, 0.88]},
    ),
    (
        "JaccardAtThresholds",
        "Set Distance",
        "Jaccard n-gram or token similarity",
        "JaccardAtThresholds('address', [0.8, 0.6])",
        {"score_thresholds": [0.9, 0.7]},
    ),
    (
        "PairwiseStringDistanceFunctionAtThresholds",
        "String Distance",
        "Custom pairwise string distance thresholding",
        "PairwiseStringDistanceFunctionAtThresholds('col', 'levenshtein', [2])",
        {"distance_function_name": "levenshtein", "distance_thresholds": [1, 2]},
    ),
    (
        "DistanceFunctionAtThresholds",
        "Numeric Distance",
        "Generic distance metric thresholds",
        "DistanceFunctionAtThresholds('lat', 'abs_diff', [0.01])",
        {"distance_function_name": "jaro_winkler_similarity", "thresholds": [0.9, 0.8]},
    ),
    (
        "ArrayIntersectAtSizes",
        "Array",
        "Array intersection size thresholds",
        "ArrayIntersectAtSizes('keywords', [2, 1])",
        {"size_thresholds": [1]},
    ),
    (
        "AbsoluteDateDifferenceAtThresholds",
        "Date",
        "Absolute day differences between dates",
        "AbsoluteDateDifferenceAtThresholds('dob', [30, 365])",
        {"thresholds": [30], "metrics": ["day"]},
    ),
    (
        "AbsoluteTimeDifferenceAtThresholds",
        "Date & Time",
        "Absolute second differences between timestamps",
        "AbsoluteTimeDifferenceAtThresholds('event_time', [60, 3600])",
        {"thresholds": [60, 3600], "metrics": ["second", "second"]},
    ),
    (
        "DistanceInKMAtThresholds",
        "Spatial",
        "Geographic distance in kilometers",
        "DistanceInKMAtThresholds('lat', 'lon', [5, 25])",
        {"km_thresholds": [5, 25]},
    ),
    ("CustomComparison", "Advanced", "Arbitrary user-defined comparison levels", "CustomComparison(...)", {}),
    (
        "NameComparison",
        "Domain Specific",
        "Specialized person name comparison with phonetic and dmeta support",
        "NameComparison('forename')",
        {"jaro_winkler_thresholds": [0.92, 0.88, 0.7]},
    ),
    (
        "ForenameSurnameComparison",
        "Domain Specific",
        "Reversed first/last name matching comparison",
        "ForenameSurnameComparison('first_name', 'surname')",
        {"jaro_winkler_thresholds": [0.92, 0.88]},
    ),
    (
        "DateOfBirthComparison",
        "Domain Specific",
        "DOB comparison accounting for day/month swaps",
        "DateOfBirthComparison('dob')",
        {"datetime_thresholds": [1, 1, 10], "datetime_metrics": ["month", "year", "year"]},
    ),
    (
        "EmailComparison",
        "Domain Specific",
        "Email comparison matching username and domain components",
        "EmailComparison('email')",
        {},
    ),
    (
        "PostcodeComparison",
        "Domain Specific",
        "Postcode comparison with outward/inward code levels",
        "PostcodeComparison('postcode')",
        {"km_thresholds": [1, 10, 100]},
    ),
    (
        "CosineSimilarityAtThresholds",
        "Vector Distance",
        "Cosine similarity thresholds on embedding or TF-IDF vectors",
        "CosineSimilarityAtThresholds('embedding', [0.9, 0.8, 0.7])",
        {"score_thresholds": [0.9, 0.8, 0.7]},
    ),
)
_BUILTIN_COMPARISONS: list[ComparisonMeta] = [
    ComparisonMeta(name=n, category=c, description=d, example=ex, default_params=dp)
    for n, c, d, ex, dp in _COMPARATOR_SPECS
]
_BUILTIN_LEVELS: list[ComparisonLevelMeta] = [
    ComparisonLevelMeta(name=n, category=c, description=d, example=ex)
    for n, c, d, ex in (
        ("ExactMatchLevel", "Basic", "Exact column match", "exact_match_level('col')"),
        ("NullLevel", "Null Handling", "One or both sides are NULL", "null_level('col')"),
        ("ElseLevel", "Fallback", "Default unmatched level", "else_level()"),
        ("LevenshteinLevel", "String", "Levenshtein edit distance <= threshold", "levenshtein_level('col', 1)"),
        (
            "DamerauLevenshteinLevel",
            "String",
            "Damerau-Levenshtein distance <= threshold",
            "damerau_levenshtein_level('col', 1)",
        ),
        ("JaroLevel", "String", "Jaro similarity >= threshold", "jaro_level('col', 0.9)"),
        ("JaroWinklerLevel", "String", "Jaro-Winkler similarity >= threshold", "jaro_winkler_level('col', 0.9)"),
        ("JaccardLevel", "String", "Jaccard similarity >= threshold", "jaccard_level('col', 0.8)"),
        (
            "PairwiseStringDistanceFunctionLevel",
            "String",
            "Generic string distance level",
            "pairwise_level('col', 'fun', 1)",
        ),
        ("DistanceFunctionLevel", "Numeric", "Generic distance level", "distance_level('col', 10)"),
        ("ArrayIntersectLevel", "Array", "Array intersection level", "array_intersect_level('col', 1)"),
        ("ArraySubsetLevel", "Array", "Array subset match level", "array_subset_level('col')"),
        (
            "ColumnsReversedLevel",
            "Multi-column",
            "Columns match in reverse order",
            "columns_reversed_level('c1', 'c2')",
        ),
        ("LiteralMatchLevel", "Basic", "Exact literal match", "literal_match_level('col')"),
        ("AbsoluteDifferenceLevel", "Numeric", "Absolute difference <= threshold", "abs_diff_level('col', 5)"),
        (
            "PercentageDifferenceLevel",
            "Numeric",
            "Percentage difference <= threshold",
            "percentage_diff_level('col', 0.05)",
        ),
        ("AbsoluteDateDifferenceLevel", "Date", "Absolute date difference <= days", "abs_date_diff_level('col', 30)"),
        (
            "AbsoluteTimeDifferenceLevel",
            "Date & Time",
            "Absolute time difference <= seconds",
            "abs_time_diff_level('col', 60)",
        ),
        ("DistanceInKMLevel", "Spatial", "KM distance <= threshold", "distance_in_km_level('lat', 'lon', 10)"),
        ("CustomLevel", "Custom", "Custom SQL expression level", "custom_level('col_l = col_r')"),
        ("And", "Composition", "Logical AND of multiple levels", "and_(l1, l2)"),
        ("Or", "Composition", "Logical OR of multiple levels", "or_(l1, l2)"),
        ("Not", "Composition", "Logical NOT of a level", "not_(l1)"),
    )
]


def _lookup_column_type(col: str) -> str | None:
    col_low = unquote_identifier(col).lower()
    found: str | None = None
    with contextlib.suppress(Exception):
        if (store := get_optional_store()) is None:
            return None
        cfg = store.read_config()
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            for tbl in resolve_input_tables(con, cfg).values():
                for row in con.execute(f"DESCRIBE {escape_identifier(tbl)}").fetchall():
                    if str(row[0]).lower() == col_low:
                        ctype = str(row[1])
                        found = found or ctype
                        if is_non_string_col_type(ctype):
                            return ctype
    return found


@router.get("", response_model=list[ComparisonConfig])
def list_comparisons(store: ProjectStore = Depends(get_current_store)) -> list[ComparisonConfig]:
    return read_config_models(store, "comparisons", ComparisonConfig)


def _validate_and_normalize_comparisons(comparisons: list[ComparisonConfig]) -> list[ComparisonConfig]:
    for comp in comparisons:
        col = comp.output_column_name or "<unknown>"
        for idx, lvl in enumerate(comp.comparison_levels, start=1):
            try:
                norm_sql = normalize_custom_level_sql(str(lvl.sql_condition))
            except (ValueError, ReadOnlySQLViolationError) as exc:
                raise prob(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "INVALID_COMPARISON_SQL",
                    f"Invalid SQL in comparison '{col}' level {idx}: {exc}",
                    'Provide a valid DuckDB boolean predicate using "<col>_l" and "<col>_r" columns (or \'ELSE\' for the terminal fallback level).',
                    title="Invalid Comparison Level SQL",
                ) from exc
            lvl.sql_condition = norm_sql
        try:
            dumped = comp.model_dump()
            _validate_cmp_dict(dumped)
            build_splink_comparison(
                "CustomComparison",
                comp.output_column_name,
                comparison_levels=dumped["comparison_levels"],
                comparison_description=comp.comparison_description or None,
            )
        except ValueError as exc:
            raise prob(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "INVALID_COMPARISON_CONFIG",
                f"Invalid comparison '{col}': {exc}",
                "Ensure each comparison has a non-empty output_column_name, valid open (0.0, 1.0) m/u probabilities, at least one non-null match level, and a trailing ELSE level.",
                title="Invalid Comparison Configuration",
            ) from exc
        for lvl in comp.comparison_levels:
            if lvl.tf_adjustment_column is not None:
                lvl.tf_adjustment_column = unquote_identifier(lvl.tf_adjustment_column)
    return comparisons


@router.put("", response_model=list[ComparisonConfig])
def update_comparisons(
    comparisons: list[ComparisonConfig], store: ProjectStore = Depends(get_current_store)
) -> list[ComparisonConfig]:
    _validate_and_normalize_comparisons(comparisons)
    save_config_models(store, "comparisons", comparisons)
    with contextlib.suppress(Exception):
        store.mark_stage_done(
            "comparisons", invalidate_downstream=True, reason="Comparisons modified"
        ) if comparisons else store.invalidate_downstream_stages("comparisons", reason="Comparisons modified")
    invalidate_cache_sync("charts")
    return comparisons


@router.get("/palette", response_model=ComparisonPaletteResponse)
def get_comparison_palette() -> ComparisonPaletteResponse:
    return ComparisonPaletteResponse(comparisons=_BUILTIN_COMPARISONS, levels=_BUILTIN_LEVELS)


@router.get("/templates", response_model=list[ComparisonTemplate])
def list_comparison_templates() -> list[ComparisonTemplate]:
    return list_builtin_templates()


_UNSAFE_COL_RE = re.compile(r"[\x00-\x1f\x7f;\"'`\\()]|--|/\*|\*/")


def _validate_compile_col(raw: str | None, field: str) -> str:
    clean = (raw or "").strip()
    if not clean or _UNSAFE_COL_RE.search(clean):
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_COMPARISON_CONFIG",
            f"Invalid '{field}' value for comparison compilation.",
            f"Provide a valid, non-empty '{field}' identifier without control or SQL special characters.",
            title="Invalid Comparison Configuration",
        )
    return clean


_COL_PARAM_KEYS = (
    "surname_col_name",
    "surname_col",
    "surname",
    "lat_col",
    "long_col",
    "dmeta_col_name",
    "forename_surname_concat_col_name",
)


def _build_compile_kwargs(
    comparison_type: str, col: str, partner: str | None, params: dict[str, Any]
) -> dict[str, Any]:
    kw = dict(params)
    for k in _COL_PARAM_KEYS:
        if k in kw and kw[k] is not None:
            kw[k] = _validate_compile_col(str(kw[k]), k)
    nt = re.sub(r"[_\s\-]+", "", comparison_type.strip().lower())
    if (
        nt in ("forenamesurnamecomparison", "forenamesurname", "namereversed", "namereversedcomparison")
        and partner
        and not any(k in kw for k in ("surname_col_name", "surname_col", "surname"))
    ):
        kw["surname_col_name"] = partner
    elif nt in ("distanceinkmatthresholds", "distanceinkm", "distancekmatthresholds", "distancekm"):
        kw.setdefault("lat_col", col)
        if partner and "long_col" not in kw:
            kw["long_col"] = partner
    elif (
        nt in ("postcodecomparison", "postcode", "zipcode", "zipcodecomparison")
        and kw.get("lat_col")
        and partner
        and "long_col" not in kw
    ):
        kw["long_col"] = partner
    elif nt in ("custom", "customcomparison") and "comparison_levels" not in kw:
        esc = col.replace('"', '""')
        kw["comparison_levels"] = [
            {
                "sql_condition": f'"{esc}_l" IS NULL OR "{esc}_r" IS NULL',
                "is_null_level": True,
                "label_for_charts": "Null",
            },
            {"sql_condition": f'"{esc}_l" = "{esc}_r"', "label_for_charts": "Exact match"},
            {"sql_condition": "ELSE", "label_for_charts": "All other comparisons"},
        ]
    return kw


def _inject_column_types(col: str, kw: dict[str, Any]) -> None:
    if "column_type" not in kw and (col_type := _lookup_column_type(col)) is not None:
        kw["column_type"] = col_type
    if (
        (sn := kw.get("surname_col_name") or kw.get("surname_col") or kw.get("surname"))
        and "surname_column_type" not in kw
        and (sn_type := _lookup_column_type(str(sn))) is not None
    ):
        kw["surname_column_type"] = sn_type


@router.post("/compile", response_model=ComparisonCompileResponse)
def compile_comparison(req: ComparisonCompileRequest) -> ComparisonCompileResponse:
    if req.comparison is not None:
        _validate_and_normalize_comparisons([req.comparison])
        target_type, col = "CustomComparison", req.comparison.output_column_name
        kw: dict[str, Any] = {
            "comparison_levels": [lv.model_dump() for lv in req.comparison.comparison_levels],
            "comparison_description": req.comparison.comparison_description or None,
        }
    else:
        col = _validate_compile_col(req.column, "column")
        partner = _validate_compile_col(req.partner_column, "partner_column") if req.partner_column else None
        target_type, kw = req.comparison_type, _build_compile_kwargs(req.comparison_type, col, partner, req.params)
        _inject_column_types(col, kw)
    try:
        compiled = build_splink_comparison(target_type, col, **kw).create_comparison_dict(req.engine_type)
        for lv in compiled.get("comparison_levels") or ():
            normalize_custom_level_sql(str(lv.get("sql_condition") or ""))
        if not compiled.get("output_column_name"):
            compiled["output_column_name"] = col
        if compiled.get("comparison_description") is None:
            compiled["comparison_description"] = ""
        return ComparisonCompileResponse.model_validate(compiled)
    except Exception as exc:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "COMPARISON_COMPILATION_ERROR",
            f"Failed to compile comparison '{col}': {exc}",
            "Check comparison type, column names, levels, and parameters.",
            title="Comparison Compilation Error",
        ) from exc


@router.get("/settings-json", response_model=SplinkSettingsJsonResponse)
def get_comparisons_settings_json(store: ProjectStore = Depends(get_current_store)) -> SplinkSettingsJsonResponse:
    cfg = store.read_config()
    if not cfg.get("comparisons"):
        srcs = cfg.get("sources") or ()
        lt_cfg = {"link_mode": cfg.get("link_mode") or cfg.get("link_type") or "dedupe_only"}
        return SplinkSettingsJsonResponse.model_validate(
            {"link_type": resolve_link_type(lt_cfg, len(srcs) if srcs else 2), "comparisons": []}
        )
    try:
        return SplinkSettingsJsonResponse.model_validate(compile_settings_dict(cfg, sql_dialect="duckdb"))
    except Exception as exc:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "SETTINGS_COMPILATION_ERROR",
            f"Failed to compile Splink settings dictionary: {exc}",
            "Check comparison levels and blocking rules for invalid SQL syntax or missing columns.",
        ) from exc
