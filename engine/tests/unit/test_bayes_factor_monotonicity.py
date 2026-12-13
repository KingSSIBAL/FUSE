"""Unit tests for the non-mutating Bayes-factor (m / u) monotonicity diagnostic."""

from __future__ import annotations

import copy
import math
from typing import Any

import pytest

from fused_engine.splink_layer.em import check_bayes_factor_monotonicity

pytestmark = pytest.mark.unit

_EXPECTED_WARNING_KEYS = frozenset(
    {
        "comparison",
        "higher_level_index",
        "higher_level_label",
        "higher_log2_bf",
        "lower_level_index",
        "lower_level_label",
        "lower_log2_bf",
        "message",
    }
)


def test_monotonic_comparisons_produce_zero_warnings() -> None:
    settings: dict[str, Any] = {
        "link_type": "dedupe_only",
        "comparisons": [
            {
                "output_column_name": "first_name",
                "comparison_levels": [
                    {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True},
                    {
                        "sql_condition": '"first_name_l" = "first_name_r"',
                        "label_for_charts": "Exact match",
                        "m_probability": 0.90,
                        "u_probability": 0.01,
                    },
                    {
                        "sql_condition": 'jaro_winkler_similarity("first_name_l", "first_name_r") >= 0.85',
                        "label_for_charts": "Jaro-Winkler >= 0.85",
                        "m_probability": 0.08,
                        "u_probability": 0.05,
                    },
                    {"sql_condition": "ELSE", "m_probability": 0.02, "u_probability": 0.94},
                ],
            }
        ],
    }

    result = check_bayes_factor_monotonicity(settings)

    assert result == {"is_monotonic": True, "warning_count": 0, "warnings": []}


def test_inverted_levels_emit_exact_warning_payload_without_mutating_input() -> None:
    settings: dict[str, Any] = {
        "comparisons": [
            {
                "output_column_name": "surname",
                "comparison_levels": [
                    {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
                    {
                        "sql_condition": '"surname_l" = "surname_r"',
                        "label_for_charts": "Exact match",
                        "m_probability": 0.20,
                        "u_probability": 0.10,
                    },
                    {
                        "sql_condition": 'jaro_winkler_similarity("surname_l", "surname_r") >= 0.85',
                        "label_for_charts": "Jaro-Winkler >= 0.85",
                        "m_probability": 0.70,
                        "u_probability": 0.05,
                    },
                    {"sql_condition": "ELSE", "m_probability": 0.10, "u_probability": 0.85},
                ],
            }
        ]
    }
    snapshot = copy.deepcopy(settings)

    result = check_bayes_factor_monotonicity(settings)

    assert settings == snapshot
    assert result["is_monotonic"] is False
    assert result["warning_count"] == 1
    assert len(result["warnings"]) == 1
    warning = result["warnings"][0]
    assert set(warning) == _EXPECTED_WARNING_KEYS
    assert warning["comparison"] == "surname"
    assert warning["higher_level_index"] == 1
    assert warning["higher_level_label"] == "Exact match"
    assert warning["higher_log2_bf"] == pytest.approx(math.log2(0.20 / 0.10), abs=1e-6)
    assert warning["lower_level_index"] == 2
    assert warning["lower_level_label"] == "Jaro-Winkler >= 0.85"
    assert warning["lower_log2_bf"] == pytest.approx(math.log2(0.70 / 0.05), abs=1e-6)
    assert "surname" in warning["message"]
    assert "Exact match" in warning["message"]
    assert "Jaro-Winkler >= 0.85" in warning["message"]


def test_null_and_else_levels_are_excluded_from_monotonicity_check() -> None:
    settings: dict[str, Any] = {
        "comparisons": [
            {
                "output_column_name": "city",
                "comparison_levels": [
                    {
                        "sql_condition": '"city_l" IS NULL OR "city_r" IS NULL',
                        "is_null_level": True,
                        "m_probability": 0.99,
                        "u_probability": 0.001,
                    },
                    {
                        "sql_condition": '"city_l" = "city_r"',
                        "label": "Exact",
                        "m_probability": 0.50,
                        "u_probability": 0.10,
                    },
                    {
                        "sql_condition": "  else  ",
                        "label": "All other comparisons",
                        "m_probability": 0.95,
                        "u_probability": 0.001,
                    },
                ],
            }
        ]
    }

    result = check_bayes_factor_monotonicity(settings)

    assert result["is_monotonic"] is True
    assert result["warning_count"] == 0
    assert result["warnings"] == []


def test_equal_or_within_tolerance_bayes_factors_not_flagged() -> None:
    settings: dict[str, Any] = {
        "comparisons": [
            {
                "output_column_name": "email",
                "comparison_levels": [
                    {"sql_condition": '"email_l" = "email_r"', "m_probability": 0.40, "u_probability": 0.08},
                    {
                        "sql_condition": 'levenshtein("email_l", "email_r") <= 1',
                        "m_probability": 0.40,
                        "u_probability": 0.08,
                    },
                    {"sql_condition": "ELSE", "m_probability": 0.20, "u_probability": 0.84},
                ],
            }
        ]
    }

    result = check_bayes_factor_monotonicity(settings)

    assert result["is_monotonic"] is True
    assert result["warning_count"] == 0


def test_multiple_inversions_and_non_finite_levels_handled_safely() -> None:
    settings: dict[str, Any] = {
        "comparisons": [
            {
                "output_column_name": "dob",
                "comparison_levels": [
                    {"sql_condition": "exact", "label": "L1", "m_probability": 0.10, "u_probability": 0.20},
                    {"sql_condition": "bad_nan", "label": "NaN", "m_probability": float("nan"), "u_probability": 0.10},
                    {"sql_condition": "bad_bool", "label": "Bool", "m_probability": True, "u_probability": 0.10},
                    {"sql_condition": "bad_zero", "label": "Zero", "m_probability": 0.0, "u_probability": 0.10},
                    {"sql_condition": "fuzzy1", "label": "L2", "m_probability": 0.40, "u_probability": 0.10},
                    {"sql_condition": "fuzzy2", "label": "L3", "m_probability": 0.80, "u_probability": 0.05},
                    {"sql_condition": "ELSE", "m_probability": 0.05, "u_probability": 0.90},
                ],
            }
        ]
    }

    result = check_bayes_factor_monotonicity(settings)

    assert result["is_monotonic"] is False
    assert result["warning_count"] == 3
    pairs = [(w["higher_level_index"], w["lower_level_index"]) for w in result["warnings"]]
    assert pairs == [(0, 4), (0, 5), (4, 5)]
    assert check_bayes_factor_monotonicity({}) == {"is_monotonic": True, "warning_count": 0, "warnings": []}
    assert check_bayes_factor_monotonicity({"comparisons": "invalid"}) == {
        "is_monotonic": True,
        "warning_count": 0,
        "warnings": [],
    }


def test_tolerance_boundary_exact_rounding_and_open_unit_prob_bounds() -> None:
    """Verify exact tolerance boundary (<= 1e-6 ok, > 1e-6 flagged), 6-decimal rounding, and strict (0, 1) bounds."""
    # Exact IEEE-754 boundary: log2(0.8000005545179366 / 0.2) == log2(0.8 / 0.2) + 1e-6.
    m_boundary = 0.8000005545179366
    assert math.log2(m_boundary / 0.2) == math.log2(0.8 / 0.2) + 1e-6
    boundary_settings: dict[str, Any] = {
        "comparisons": [
            {
                "output_column_name": "tol_exact",
                "comparison_levels": [
                    {"sql_condition": "l1", "m_probability": 0.8, "u_probability": 0.2},
                    {"sql_condition": "l2", "m_probability": m_boundary, "u_probability": 0.2},
                ],
            }
        ]
    }
    assert check_bayes_factor_monotonicity(boundary_settings)["is_monotonic"] is True

    small_inv = check_bayes_factor_monotonicity(
        {
            "comparisons": [
                {
                    "column_name": "small_inv",
                    "comparison_levels": [
                        {"label": "OnlyLabel", "m_probability": 0.3, "u_probability": 0.7},
                        {"sql_condition": "sql_only", "m_probability": 0.37, "u_probability": 0.7},
                    ],
                }
            ]
        }
    )
    assert small_inv["is_monotonic"] is False
    w = small_inv["warnings"][0]
    assert w["comparison"] == "small_inv"
    assert w["higher_level_label"] == "OnlyLabel"
    assert w["lower_level_label"] == "sql_only"
    assert w["higher_log2_bf"] == round(math.log2(0.3 / 0.7), 6)
    assert w["lower_log2_bf"] == round(math.log2(0.37 / 0.7), 6)

    out_of_bounds = check_bayes_factor_monotonicity(
        {
            "comparisons": [
                {
                    "output_column_name": "bounds",
                    "comparison_levels": [
                        {"label": "neg_m", "m_probability": -0.2, "u_probability": 0.5},
                        {"label": "valid_hi", "m_probability": 0.8, "u_probability": 0.1},
                        {"label": "one_m", "m_probability": 1.0, "u_probability": 0.01},
                        {"label": "over_one_m", "m_probability": 1.5, "u_probability": 0.01},
                        {"label": "valid_lo", "m_probability": 0.2, "u_probability": 0.4},
                    ],
                }
            ]
        }
    )
    assert out_of_bounds["is_monotonic"] is True


def test_null_level_low_bf_and_non_mapping_or_str_sequences_handled_cleanly() -> None:
    """Verify low-BF null level is excluded, non-mapping comparisons do not abort loop, and str/None levels are skipped."""
    settings: dict[str, Any] = {
        "comparisons": [
            "not_a_mapping",
            {
                "output_column_name": "null_low",
                "comparison_levels": [
                    {"sql_condition": "null_cond", "is_null_level": True, "m_probability": 0.01, "u_probability": 0.9},
                    {"sql_condition": "exact", "m_probability": 0.9, "u_probability": 0.01},
                ],
            },
            {"output_column_name": "str_levels", "comparison_levels": "not_a_list"},
            {"output_column_name": "none_levels", "comparison_levels": None},
            {
                "comparison_levels": [
                    {"m_probability": 0.2, "u_probability": 0.5},
                    {"m_probability": 0.8, "u_probability": 0.1},
                ]
            },
        ]
    }
    res = check_bayes_factor_monotonicity(settings)
    assert res["is_monotonic"] is False
    assert res["warning_count"] == 1
    w = res["warnings"][0]
    assert (w["comparison"], w["higher_level_label"], w["lower_level_label"]) == ("unknown", "level_0", "level_1")
