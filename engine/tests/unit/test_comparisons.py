"""Unit tests for comparison schema bounds (T4-03), case-insensitive column type lookup (P2-A4-02), and comparison templates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

import fused_engine.api.routers.comparisons as cmp_router
from fused_engine.comparisons import hoist_sentinel_null_level, list_builtin_templates
from fused_engine.errors import FuseProblemError
from fused_engine.schemas import ComparisonConfig, ComparisonLevel

if TYPE_CHECKING:
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore


@pytest.mark.parametrize("bad_prob", [0.0, 1.0, -0.1, 1.1])
def test_comparison_level_rejects_degenerate_m_and_u_probabilities(bad_prob: float) -> None:
    """Verify T4-03 rejects m_probability and u_probability outside the open interval (0.0, 1.0)."""
    with pytest.raises(ValidationError):
        ComparisonLevel(sql_condition='"fn_l" = "fn_r"', m_probability=bad_prob)
    with pytest.raises(ValidationError):
        ComparisonLevel(sql_condition='"fn_l" = "fn_r"', u_probability=bad_prob)


def test_comparison_level_accepts_interior_probabilities_and_builtin_templates() -> None:
    """Verify interior (0.0, 1.0) probabilities validate cleanly and built-in templates hoist sentinels."""
    lvl = ComparisonLevel(sql_condition='"fn_l" = "fn_r"', m_probability=0.95, u_probability=0.05)
    assert lvl.m_probability == 0.95
    assert lvl.u_probability == 0.05
    templates = list_builtin_templates()
    assert [t.id for t in templates] == ["person_template", "company_template", "org_simhash_branch_template"]
    s2br_tpl = templates[2]
    assert [c.output_column_name for c in s2br_tpl.comparisons] == ["company_name", "postcode", "registration_number"]
    reg_sqls = [lv.sql_condition for lv in s2br_tpl.comparisons[2].comparison_levels]
    assert any("<= 1" in s for s in reg_sqls)
    assert any("<= 2" in s for s in reg_sqls)
    hoisted = hoist_sentinel_null_level(
        {
            "output_column_name": "bio",
            "comparison_levels": [
                {
                    "sql_condition": '"bio_l" IS NULL OR "bio_r" IS NULL OR jaccard("bio_l", "bio_r") = -100',
                    "is_null_level": True,
                },
                {"sql_condition": 'jaccard("bio_l", "bio_r") >= 0.8', "tf_adjustment_column": '"bio"'},
                {"sql_condition": "ELSE"},
            ],
        }
    )
    assert 'length("bio_l") = 0' in hoisted.comparison_levels[0].sql_condition
    assert hoisted.comparison_levels[1].tf_adjustment_column == "bio"


@pytest.mark.asyncio
async def test_put_and_compile_comparisons_reject_degenerate_probabilities_and_invalid_splink_spec(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify PUT /api/v1/comparisons and POST /api/v1/comparisons/compile reject 0.0/1.0 probabilities without corrupting config."""
    valid_payload = [
        {
            "output_column_name": "first_name",
            "comparison_levels": [
                {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True},
                {"sql_condition": '"first_name_l" = "first_name_r"', "m_probability": 0.9, "u_probability": 0.1},
                {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
            ],
        }
    ]
    ok_put = await client.put("/api/v1/comparisons", json=valid_payload)
    assert ok_put.status_code == 200

    for bad_key, bad_val in (
        ("m_probability", 0.0),
        ("m_probability", 1.0),
        ("u_probability", 0.0),
        ("u_probability", 1.0),
    ):
        bad_cmp = {
            "output_column_name": "first_name",
            "comparison_levels": [
                {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True},
                {"sql_condition": '"first_name_l" = "first_name_r"', bad_key: bad_val},
                {"sql_condition": "ELSE"},
            ],
        }
        put_resp = await client.put("/api/v1/comparisons", json=[bad_cmp])
        compile_resp = await client.post("/api/v1/comparisons/compile", json={"comparison": bad_cmp})
        assert put_resp.status_code == 422
        assert compile_resp.status_code == 422

    saved = temp_project_store.read_config().get("comparisons", [])
    assert len(saved) == 1
    assert saved[0]["comparison_levels"][1]["m_probability"] == 0.9

    bypass_lvl = ComparisonLevel.model_construct(
        sql_condition='"fn_l" = "fn_r"',
        label="",
        label_for_charts="",
        is_null_level=False,
        m_probability=1.0,
        u_probability=0.0,
    )
    else_lvl = ComparisonLevel(sql_condition="ELSE")
    bypass_cmp = ComparisonConfig.model_construct(
        output_column_name="fn", comparison_description="", comparison_levels=[bypass_lvl, else_lvl]
    )
    with pytest.raises((HTTPException, FuseProblemError)) as exc_info:
        cmp_router.update_comparisons([bypass_cmp], store=temp_project_store)
    status_code = getattr(exc_info.value, "status_code", None)
    assert status_code == 422


@pytest.mark.asyncio
async def test_compile_comparison_casts_mixed_case_non_string_columns(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify P2-A4-02 resolves column types case-insensitively so mixed-case numeric columns receive VARCHAR casts."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_mc (unique_id INT, BirthYear INT, PartnerZip BIGINT); INSERT INTO src_mc VALUES (1, 1990, 90210), (2, 1991, 90211);"
    )
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "mc"}]})

    jw_low = await client.post(
        "/api/v1/comparisons/compile",
        json={
            "comparison_type": "JaroWinklerAtThresholds",
            "column": "birthyear",
            "params": {"score_thresholds": [0.9]},
        },
    )
    jw_up = await client.post(
        "/api/v1/comparisons/compile",
        json={
            "comparison_type": "JaroWinklerAtThresholds",
            "column": "BIRTHYEAR",
            "params": {"score_thresholds": [0.9]},
        },
    )
    fs_resp = await client.post(
        "/api/v1/comparisons/compile",
        json={
            "comparison_type": "ForenameSurnameComparison",
            "column": "birthyear",
            "partner_column": "PARTNERZIP",
            "params": {"jaro_winkler_thresholds": [0.9]},
        },
    )

    assert jw_low.status_code == 200
    assert jw_up.status_code == 200
    assert fs_resp.status_code == 200
    low_sqls = " ".join(lv["sql_condition"] for lv in jw_low.json()["comparison_levels"])
    up_sqls = " ".join(lv["sql_condition"] for lv in jw_up.json()["comparison_levels"])
    fs_sqls = " ".join(lv["sql_condition"] for lv in fs_resp.json()["comparison_levels"])
    assert "CAST(" in low_sqls.upper()
    assert any(tok in low_sqls.upper() for tok in ("AS TEXT", "AS VARCHAR"))
    assert "CAST(" in up_sqls.upper()
    assert "CAST(" in fs_sqls.upper()


@pytest.mark.asyncio
async def test_pr43_84_98_compile_uppercase_similarity_and_hoist_cast_text_nonzero_null(client: AsyncClient) -> None:
    """Verify PR43-84 /compile uppercase JARO_WINKLER_SIMILARITY and PR43-98 CAST(... AS TEXT) + is_null_level at index > 0."""
    resp = await client.post(
        "/api/v1/comparisons/compile",
        json={
            "comparison_type": "DistanceFunctionAtThresholds",
            "column": "surname",
            "params": {"distance_function_name": "JARO_WINKLER_SIMILARITY", "thresholds": [0.75, 0.9]},
        },
    )
    assert resp.status_code == 200
    sqls = [lv["sql_condition"] for lv in resp.json()["comparison_levels"]]
    assert any(">= 0.9" in s for s in sqls)
    assert not any("<=" in s for s in sqls)

    hoisted = hoist_sentinel_null_level(
        {
            "output_column_name": "zip",
            "comparison_levels": [
                {"sql_condition": '"zip_l" = "zip_r"', "label_for_charts": "Exact"},
                {
                    "sql_condition": '"zip_l" IS NULL OR "zip_r" IS NULL',
                    "is_null_level": True,
                    "label_for_charts": "Null",
                },
                {
                    "sql_condition": 'jaro_winkler_similarity(CAST("zip_l" AS TEXT), CAST("zip_r" AS TEXT)) >= 0.9',
                    "label_for_charts": "JW >= 0.9",
                },
                {"sql_condition": "ELSE", "label_for_charts": "Else"},
            ],
        }
    )
    null_cond = hoisted.comparison_levels[1].sql_condition
    assert 'jaro_winkler_similarity(CAST("zip_l" AS TEXT), CAST("zip_r" AS TEXT)) = -100' in null_cond
    assert 'length(CAST("zip_l" AS TEXT)) = 0' in null_cond


def test_hoist_sentinel_null_level_edge_cases_and_field_preservation() -> None:
    """Kill comparisons.py mutants on CAST jaccard, damerau_levenshtein, labels, TF defaults, null wrapping, and description."""
    c_jac = hoist_sentinel_null_level(
        {
            "output_column_name": "bio",
            "comparison_description": "Bio Jaccard",
            "comparison_levels": [
                {
                    "sql_condition": 'jaccard("bio_l", "bio_r") = -100',
                    "is_null_level": True,
                    "label_for_charts": "Null",
                },
                {
                    "sql_condition": 'jaccard(CAST("bio_l" AS VARCHAR), CAST("bio_r" AS VARCHAR)) >= 0.8',
                    "label_for_charts": "OnlyCharts",
                    "tf_adjustment_column": '"bio"',
                },
                {"sql_condition": '"bio_l" = "bio_r"', "label": "OnlyLabel", "tf_adjustment_column": ""},
                {
                    "sql_condition": '"bio_l" != "bio_r" AND length("bio_l") = length("bio_r")',
                    "label": "MyLabel",
                    "label_for_charts": "MyCharts",
                    "tf_adjustment": True,
                },
                {"sql_condition": "ELSE", "label": "Else"},
            ],
        }
    )
    assert c_jac.comparison_description == "Bio Jaccard"
    assert c_jac.comparison_levels[0].sql_condition == (
        '"bio_l" IS NULL OR "bio_r" IS NULL OR length(CAST("bio_l" AS VARCHAR)) = 0 OR length(CAST("bio_r" AS VARCHAR)) = 0'
    )
    lv_charts, lv_lbl, lv_both = c_jac.comparison_levels[1:4]
    assert lv_charts.label_for_charts == "OnlyCharts"
    assert lv_charts.label == "OnlyCharts"
    assert lv_charts.tf_adjustment is True
    assert lv_charts.tf_adjustment_column == "bio"
    assert lv_charts.disable_tf_exact_match_detection is False
    assert lv_charts.fix_m_probability is False
    assert lv_charts.fix_u_probability is False
    assert lv_lbl.label_for_charts == "OnlyLabel"
    assert lv_lbl.label == "OnlyLabel"
    assert lv_lbl.tf_adjustment_column is None
    assert lv_lbl.tf_adjustment is False
    assert lv_both.label == "MyLabel"
    assert lv_both.label_for_charts == "MyCharts"
    assert lv_both.tf_adjustment is True

    c_dlev = hoist_sentinel_null_level(
        {
            "output_column_name": "name",
            "comparison_levels": [
                {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
                {"sql_condition": 'damerau_levenshtein("name_l", "name_r") <= 1'},
                {"sql_condition": "ELSE"},
            ],
        }
    )
    assert c_dlev.comparison_levels[0].sql_condition == (
        'damerau_levenshtein("name_l", "name_r") = -100 OR length("name_l") = 0 OR length("name_r") = 0 '
        'OR "name_l" IS NULL OR "name_r" IS NULL'
    )

    c_and = hoist_sentinel_null_level(
        {
            "output_column_name": "zip",
            "comparison_levels": [
                {"sql_condition": '"zip_l" IS NULL AND "zip_r" IS NULL', "is_null_level": True},
                {"sql_condition": 'jaro_winkler_similarity("zip_l", "zip_r") >= 0.9'},
                {"sql_condition": "ELSE"},
            ],
        }
    )
    assert c_and.comparison_levels[0].sql_condition == (
        'jaro_winkler_similarity("zip_l", "zip_r") = -100 OR length("zip_l") = 0 OR length("zip_r") = 0 '
        'OR ("zip_l" IS NULL AND "zip_r" IS NULL)'
    )

    c_or = hoist_sentinel_null_level(
        {
            "output_column_name": "zip",
            "comparison_levels": [
                {"sql_condition": '"zip_l" IS NULL OR "zip_r" IS NULL', "is_null_level": True},
                {"sql_condition": 'jaro_winkler_similarity("zip_l", "zip_r") >= 0.9'},
                {"sql_condition": "ELSE"},
            ],
        }
    )
    assert c_or.comparison_levels[0].sql_condition == (
        'jaro_winkler_similarity("zip_l", "zip_r") = -100 OR length("zip_l") = 0 OR length("zip_r") = 0 '
        'OR "zip_l" IS NULL OR "zip_r" IS NULL'
    )
