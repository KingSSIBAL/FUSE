"""Unit tests for comparison builders, 19-comparator palette, built-in templates, compile modes, and CRUD routes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from fused_engine.api.routers.blocking import estimate_suggestion_pairs
from fused_engine.api.routers.comparisons import get_comparison_palette, get_comparisons_settings_json
from fused_engine.api.routers.ingest import refresh_mapped_source_views
from fused_engine.comparisons import hoist_sentinel_null_level, list_builtin_templates
from fused_engine.ingest import _invalidate_source_caches
from fused_engine.presets import _PRESET_CONFIGS
from fused_engine.schemas import ComparisonConfig, ComparisonTemplate
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.settings import build_splink_comparison, compile_settings_dict
from fused_engine.sqlutil import sql_str, table_exists

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import duckdb
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore


def _comp_dict(ctype: str, col: str, **params: Any) -> dict[str, Any]:
    comp_obj: Any = build_splink_comparison(ctype, col, **params).get_comparison("duckdb")
    return dict(comp_obj.as_dict())


@pytest.mark.parametrize(
    ("ctype", "col", "params", "min_lvls", "sub"),
    [
        ("ExactMatch", "fn", {}, 3, '"fn_l" = "fn_r"'),
        ("LevenshteinAtThresholds", "fn", {"distance_thresholds": [1, 2]}, 4, "levenshtein"),
        ("DamerauLevenshteinAtThresholds", "fn", {"distance_thresholds": [1]}, 3, "damerau"),
        ("JaroWinklerAtThresholds", "fn", {"score_thresholds": [0.95, 0.88]}, 4, "jaro_winkler"),
        ("JaccardAtThresholds", "fn", {"score_thresholds": [0.8]}, 3, "jaccard"),
        ("ArrayIntersectAtSizes", "dm", {"size_thresholds": [1]}, 3, "intersect"),
        ("NameComparison", "fn", {"dmeta_col_name": "fn_dm"}, 5, "intersect"),
        ("ForenameSurnameComparison", "fn", {"surname_col_name": "sn"}, 5, "sn_l"),
        ("DateOfBirthComparison", "dob", {"input_is_string": True}, 6, "try_strptime"),
        ("PostcodeComparison", "pc", {}, 5, "pc_l"),
        ("EmailComparison", "em", {}, 5, "em_l"),
    ],
)
def test_comparison_builders(ctype: str, col: str, params: dict[str, Any], min_lvls: int, sub: str) -> None:
    """Verify comparison builders and custom level rewriting across comparison types."""
    d = _comp_dict(ctype, col, **params)
    assert len(d["comparison_levels"]) >= min_lvls
    assert any(sub.lower() in lv["sql_condition"].lower() for lv in d["comparison_levels"])


def test_builtin_templates_exact_specification() -> None:
    """Verify built-in person and company templates use splink.comparison_library with quoted _l/_r -100 sentinel hoisting."""
    templates = list_builtin_templates()
    assert [t.id for t in templates] == ["person_template", "company_template", "org_simhash_branch_template"]

    pt = templates[0]
    assert pt.name == "Person Demographic Template"
    assert pt.description == "Standard template for matching individuals"
    assert pt.columns == ["first_name", "surname", "dob", "email"]
    assert ComparisonTemplate.model_validate_json(pt.model_dump_json()).id == "person_template"
    assert [c.output_column_name for c in pt.comparisons] == ["first_name_surname", "dob", "email"]

    fs_cmp, dob_cmp, email_cmp = pt.comparisons
    assert fs_cmp.comparison_levels[0].is_null_level is True
    assert 'jaro_winkler_similarity("first_name_l", "first_name_r") = -100' in fs_cmp.comparison_levels[0].sql_condition
    assert 'jaro_winkler_similarity("surname_l", "surname_r") = -100' in fs_cmp.comparison_levels[0].sql_condition
    assert any(
        '"first_name_l" = "surname_r" AND "first_name_r" = "surname_l"' in lv.sql_condition
        for lv in fs_cmp.comparison_levels
    )
    assert {lv.tf_adjustment_column for lv in fs_cmp.comparison_levels if lv.tf_adjustment_column} == {
        "first_name",
        "surname",
    }

    assert dob_cmp.comparison_levels[0].is_null_level is True
    assert 'levenshtein("dob_l", "dob_r") = -100' in dob_cmp.comparison_levels[0].sql_condition
    assert any("try_strptime" in lv.sql_condition for lv in dob_cmp.comparison_levels)

    assert email_cmp.comparison_levels[0].is_null_level is True
    assert 'jaro_winkler_similarity("email_l", "email_r") = -100' in email_cmp.comparison_levels[0].sql_condition
    assert any("regexp_extract" in lv.sql_condition for lv in email_cmp.comparison_levels)

    ct = templates[1]
    assert ct.name == "Company Matching Template"
    assert ct.description == "Template for corporate entity deduplication"
    assert ct.columns == ["company_name", "contact_name", "postcode", "registration_number"]
    assert [c.output_column_name for c in ct.comparisons] == [
        "company_name",
        "contact_name",
        "postcode",
        "registration_number",
    ]
    assert (
        'jaro_winkler_similarity("company_name_l", "company_name_r") = -100'
        in ct.comparisons[0].comparison_levels[0].sql_condition
    )
    assert (
        'jaro_winkler_similarity("contact_name_l", "contact_name_r") = -100'
        in ct.comparisons[1].comparison_levels[0].sql_condition
    )
    assert ct.comparisons[2].comparison_levels[0].sql_condition == '"postcode_l" IS NULL OR "postcode_r" IS NULL'
    assert any("regexp_extract" in lv.sql_condition for lv in ct.comparisons[2].comparison_levels)
    assert (
        'levenshtein("registration_number_l", "registration_number_r") = -100'
        in ct.comparisons[3].comparison_levels[0].sql_condition
    )


def test_builtin_templates_dob_null_and_company_reg_thresholds() -> None:
    """Kill comparisons.py mutants on DateOfBirthComparison invalid_dates_as_null=True and company registration_number thresholds."""
    templates = list_builtin_templates()
    dob_null_sql = templates[0].comparisons[1].comparison_levels[0].sql_condition
    assert "try_strptime" in dob_null_sql

    reg_sqls = [lv.sql_condition for lv in templates[1].comparisons[3].comparison_levels]
    assert reg_sqls[1:] == [
        '"registration_number_l" = "registration_number_r"',
        'levenshtein("registration_number_l", "registration_number_r") <= 1',
        'levenshtein("registration_number_l", "registration_number_r") <= 2',
        "ELSE",
    ]


def test_comparison_palette_and_linker_predict(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify comparison palette catalog metadata, settings link_type mapping, and Linker predict on person_template."""
    palette = get_comparison_palette()
    assert len(palette.comparisons) == 19
    assert len(palette.levels) == 23
    by_name = {c.name: c for c in palette.comparisons}
    assert by_name["JaroWinklerAtThresholds"].default_params == {"score_thresholds": [0.92, 0.88]}
    assert by_name["LevenshteinAtThresholds"].default_params == {"distance_thresholds": [1, 2]}
    assert by_name["ForenameSurnameComparison"].default_params == {"jaro_winkler_thresholds": [0.92, 0.88]}

    pt = list_builtin_templates()[0]
    temp_project_store.write_config({**temp_project_store.read_config(), "link_mode": "link"})
    settings_res = get_comparisons_settings_json(store=temp_project_store)
    assert settings_res.link_type == "link_only"

    ephemeral_duckdb_con.execute(
        "CREATE TABLE p (unique_id INT, first_name VARCHAR, surname VARCHAR, dob VARCHAR, email VARCHAR); INSERT INTO p VALUES (1,'Alice','Smith','1990-01-01','alice@example.com'),(2,'Alicia','Smith','1990-01-02','alicia@example.com')"
    )
    ps = compile_settings_dict({"link_type": "dedupe_only", "comparisons": [x.model_dump() for x in pt.comparisons]})
    assert create_splink_linker(ephemeral_duckdb_con, "p", ps).inference.predict().as_duckdbpyrelation().fetchone()


@pytest.mark.asyncio
async def test_comparisons_crud_and_validation_routes(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify GET/PUT /api/v1/comparisons normalization, round-trip, validation errors, stage staleness, and charts cache invalidation."""
    assert (await client.get("/api/v1/comparisons")).json() == []
    assert (await client.post("/api/v1/comparisons", json=[])).status_code == 405

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_cmp_cache (unique_id INT, first_name VARCHAR); INSERT INTO src_cmp_cache VALUES (1, 'Alice')"
    )
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "cmp_cache"}]})
    await client.get("/api/v1/charts/completeness", params={"source_name": "cmp_cache"})
    assert (await client.get("/api/v1/charts/completeness", params={"source_name": "cmp_cache"})).headers.get(
        "X-Fuse-Cache"
    ) == "HIT"
    temp_project_store.mark_stage_done("training")

    payload = [
        {
            "output_column_name": "first_name",
            "comparison_levels": [
                {
                    "sql_condition": "l.first_name IS NULL OR r.first_name IS NULL",
                    "is_null_level": True,
                    "label": "Null",
                },
                {"sql_condition": "l.first_name = r.first_name", "label": "Exact"},
                {"sql_condition": "ELSE", "label": "All other"},
            ],
        }
    ]
    put_res = await client.put("/api/v1/comparisons", json=payload)
    assert put_res.status_code == 200
    saved = put_res.json()
    assert [lv["sql_condition"] for lv in saved[0]["comparison_levels"]] == [
        '"first_name_l" IS NULL OR "first_name_r" IS NULL',
        '"first_name_l" = "first_name_r"',
        "ELSE",
    ]
    assert (await client.get("/api/v1/comparisons")).json() == saved

    stages = temp_project_store.get_stage_state()
    assert stages["comparisons"]["status"] == "done"
    assert stages["training"]["status"] == "stale"
    assert (await client.get("/api/v1/charts/completeness", params={"source_name": "cmp_cache"})).headers.get(
        "X-Fuse-Cache"
    ) == "MISS"

    bad_sql = await client.put(
        "/api/v1/comparisons",
        json=[
            {
                "output_column_name": "fn",
                "comparison_levels": [{"sql_condition": "other.fn = r.fn"}, {"sql_condition": "ELSE"}],
            }
        ],
    )
    assert bad_sql.status_code == 422
    assert bad_sql.json()["code"] == "INVALID_COMPARISON_SQL"

    bad_cfg = await client.put(
        "/api/v1/comparisons",
        json=[{"output_column_name": "fn", "comparison_levels": [{"sql_condition": "l.fn = r.fn"}]}],
    )
    assert bad_cfg.status_code == 422
    assert bad_cfg.json()["code"] == "INVALID_COMPARISON_CONFIG"

    temp_project_store.mark_stage_done("training")
    clear_res = await client.put("/api/v1/comparisons", json=[])
    assert clear_res.status_code == 200
    assert clear_res.json() == []
    assert (await client.get("/api/v1/comparisons")).json() == []
    assert temp_project_store.get_stage_state()["training"]["status"] == "stale"


def test_absolute_date_and_time_difference_comparison_builders() -> None:
    """Verify AbsoluteDateDifferenceAtThresholds and AbsoluteTimeDifferenceAtThresholds repeat default metrics for multiple thresholds."""
    date_multi = _comp_dict("AbsoluteDateDifferenceAtThresholds", "dob", thresholds=[30, 365])
    time_default = _comp_dict("AbsoluteTimeDifferenceAtThresholds", "evt_ts")
    time_multi = _comp_dict(
        "AbsoluteTimeDifferenceAtThresholds", "evt_ts", column_type="TIMESTAMP", thresholds=[10, 60, 3600]
    )

    assert len(date_multi["comparison_levels"]) == 5
    assert any("<= 365 day" in lv["label_for_charts"] for lv in date_multi["comparison_levels"])
    assert len(time_default["comparison_levels"]) == 5
    assert any("<= 3600 second" in lv["label_for_charts"] for lv in time_default["comparison_levels"])
    assert len(time_multi["comparison_levels"]) == 6
    assert all("try_strptime" not in lv["sql_condition"] for lv in time_multi["comparison_levels"])


def test_datetime_single_element_metrics_list_expands_to_thresholds() -> None:
    """Verify single-element metrics list/tuple repeats to match multi-element thresholds in date/time difference builders."""
    date_single = _comp_dict("AbsoluteDateDifferenceAtThresholds", "dob", thresholds=[30, 365], metrics=["day"])
    time_single = _comp_dict(
        "AbsoluteTimeDifferenceAtThresholds",
        "evt_ts",
        column_type="TIMESTAMP",
        thresholds=[60, 3600],
        metrics=("minute",),
    )

    assert len(date_single["comparison_levels"]) == 5
    assert any("<= 30 day" in lv["label_for_charts"] for lv in date_single["comparison_levels"])
    assert any("<= 365 day" in lv["label_for_charts"] for lv in date_single["comparison_levels"])
    assert len(time_single["comparison_levels"]) == 5
    assert any("<= 60 minute" in lv["label_for_charts"] for lv in time_single["comparison_levels"])
    assert any("<= 3600 minute" in lv["label_for_charts"] for lv in time_single["comparison_levels"])


@pytest.mark.parametrize(
    ("kwargs", "expected_substrings", "expected_len"),
    [
        ({"datetime_thresholds": [1, 10]}, ["<= 1 year", "<= 10 year"], 6),
        ({"datetime_thresholds": [1, 10], "datetime_metrics": ["year"]}, ["<= 1 year", "<= 10 year"], 6),
        ({"datetime_thresholds": [1, 10], "datetime_metrics": "year"}, ["<= 1 year", "<= 10 year"], 6),
        ({"datetime_thresholds": 5}, ["<= 5 year"], 5),
        ({"datetime_thresholds": None}, ["<= 1 month", "<= 1 year", "<= 10 year"], 7),
        ({"datetime_thresholds": ()}, ["<= 1 month", "<= 1 year", "<= 10 year"], 7),
        ({"datetime_thresholds": None, "datetime_metrics": "month"}, ["<= 1 month", "<= 10 month"], 7),
    ],
)
def test_dob_comparison_normalizes_thresholds_and_metrics(
    kwargs: dict[str, Any], expected_substrings: list[str], expected_len: int
) -> None:
    """Verify DateOfBirthComparison normalizes None/empty/scalar thresholds and broadcasts single/omitted metrics."""
    dob = _comp_dict("DateOfBirthComparison", "dob", **kwargs)
    labels = [lv["label_for_charts"] for lv in dob["comparison_levels"]]

    assert len(labels) == expected_len
    for sub in expected_substrings:
        assert any(sub in lbl for lbl in labels)


def test_absolute_date_difference_empty_tuple_thresholds_uses_default() -> None:
    """Verify AbsoluteDateDifferenceAtThresholds falls back to default thresholds when thresholds=()."""
    date_empty = _comp_dict("AbsoluteDateDifferenceAtThresholds", "dob", thresholds=())

    assert len(date_empty["comparison_levels"]) == 4
    assert any("<= 30 day" in lv["label_for_charts"] for lv in date_empty["comparison_levels"])


@pytest.mark.asyncio
async def test_comparisons_palette_19_and_compile_modes(client: AsyncClient) -> None:
    """Verify /palette exposes all 19 Splink 5 comparators and /compile supports library builders, 2-col partner_column, and legacy req.comparison."""
    pal_res = await client.get("/api/v1/comparisons/palette")
    assert pal_res.status_code == 200
    pal_names = [c["name"] for c in pal_res.json()["comparisons"]]
    assert len(pal_names) == 19
    assert "CosineSimilarityAtThresholds" in pal_names
    assert "DistanceInKMAtThresholds" in pal_names

    for cname in pal_names:
        comp_res = await client.post(
            "/api/v1/comparisons/compile", json={"comparison_type": cname, "column": "col_a", "partner_column": "col_b"}
        )
        assert comp_res.status_code == 200, f"Failed to compile {cname}: {comp_res.text}"
        body = comp_res.json()
        assert body["output_column_name"]
        assert len(body["comparison_levels"]) >= 2

    jw = (
        await client.post(
            "/api/v1/comparisons/compile", json={"comparison_type": "JaroWinklerAtThresholds", "column": "first_name"}
        )
    ).json()
    assert jw["output_column_name"] == "first_name"
    assert any("jaro_winkler_similarity" in lv["sql_condition"] for lv in jw["comparison_levels"])

    fn_sn = (
        await client.post(
            "/api/v1/comparisons/compile",
            json={"comparison_type": "ForenameSurnameComparison", "column": "first_name", "partner_column": "surname"},
        )
    ).json()
    assert fn_sn["output_column_name"] == "first_name_surname"
    assert any("surname_l" in lv["sql_condition"] for lv in fn_sn["comparison_levels"])

    dist_km = (
        await client.post(
            "/api/v1/comparisons/compile",
            json={
                "comparison_type": "DistanceInKMAtThresholds",
                "column": "lat",
                "partner_column": "lon",
                "params": {"km_thresholds": [5, 25]},
            },
        )
    ).json()
    assert dist_km["output_column_name"] == "lat_lon"
    assert len(dist_km["comparison_levels"]) == 4

    pc_geo = (
        await client.post(
            "/api/v1/comparisons/compile",
            json={
                "comparison_type": "PostcodeComparison",
                "column": "pc",
                "partner_column": "lon",
                "params": {"lat_col": "lat"},
            },
        )
    ).json()
    assert any("lon_l" in lv["sql_condition"] for lv in pc_geo["comparison_levels"])

    cos = (
        await client.post(
            "/api/v1/comparisons/compile",
            json={
                "comparison_type": "CosineSimilarityAtThresholds",
                "column": "vec",
                "params": {"score_thresholds": [0.9, 0.75]},
            },
        )
    ).json()
    assert cos["output_column_name"] == "vec"
    assert any(
        "cosine" in lv["sql_condition"].lower() or "list_cosine_similarity" in lv["sql_condition"].lower()
        for lv in cos["comparison_levels"]
    )

    legacy_payload = {
        "comparison": {
            "output_column_name": "city",
            "comparison_description": "City exact",
            "comparison_levels": [
                {"sql_condition": "l.city IS NULL OR r.city IS NULL", "is_null_level": True, "label": "Null"},
                {"sql_condition": "l.city = r.city", "label": "Exact"},
                {"sql_condition": "ELSE", "label": "Else"},
            ],
        }
    }
    leg_res = await client.post("/api/v1/comparisons/compile", json=legacy_payload)
    assert leg_res.status_code == 200
    assert leg_res.json()["output_column_name"] == "city"
    assert leg_res.json()["comparison_levels"][1]["sql_condition"] == '"city_l" = "city_r"'


@pytest.mark.asyncio
async def test_comparisons_compile_rfc9457_injection_guards(client: AsyncClient) -> None:
    """Verify /compile rejects missing columns, unsafe identifiers, unknown comparators, and injected params with 422."""
    missing_col = await client.post("/api/v1/comparisons/compile", json={"comparison_type": "ExactMatch"})
    assert missing_col.status_code == 422
    assert missing_col.json()["code"] == "INVALID_COMPARISON_CONFIG"

    for bad_col in ("fn; DROP TABLE x", "fn\x00", "fn' OR '1'='1", "fn -- comment"):
        bad_c = await client.post(
            "/api/v1/comparisons/compile", json={"comparison_type": "ExactMatch", "column": bad_col}
        )
        bad_p = await client.post(
            "/api/v1/comparisons/compile",
            json={"comparison_type": "ForenameSurnameComparison", "column": "fn", "partner_column": bad_col},
        )
        assert bad_c.status_code == 422
        assert bad_c.json()["code"] == "INVALID_COMPARISON_CONFIG"
        assert bad_p.status_code == 422
        assert bad_p.json()["code"] == "INVALID_COMPARISON_CONFIG"

    unk = await client.post("/api/v1/comparisons/compile", json={"comparison_type": "NoSuchComparator", "column": "fn"})
    assert unk.status_code == 422
    assert unk.json()["code"] == "COMPARISON_COMPILATION_ERROR"

    injected_cases = [
        {
            "comparison_type": "DistanceFunctionAtThresholds",
            "column": "fn",
            "params": {"distance_function_name": "coalesce(1, 1) <= 1 OR EXISTS (SELECT 1 FROM read_csv('x')) --"},
        },
        {
            "comparison_type": "DistanceFunctionAtThresholds",
            "column": "fn",
            "params": {"distance_function_name": "read_csv"},
        },
        {
            "comparison_type": "PairwiseStringDistanceFunctionAtThresholds",
            "column": "fn",
            "params": {"distance_function_name": "read_csv"},
        },
        {"comparison_type": "LevenshteinAtThresholds", "column": "fn", "params": {"distance_thresholds": ["1 OR 1=1"]}},
        {
            "comparison_type": "DistanceInKMAtThresholds",
            "column": "lat",
            "partner_column": "lon",
            "params": {"km_thresholds": ["1 OR EXISTS (SELECT 1 FROM read_csv('x')) --"]},
        },
        {"comparison_type": "PostcodeComparison", "column": "pc", "params": {"km_thresholds": ["1 OR 1=1"]}},
        {
            "comparison_type": "DateOfBirthComparison",
            "column": "dob",
            "params": {"datetime_format": "%Y') OR EXISTS (SELECT 1 FROM read_csv('x')) OR ('a"},
        },
        {
            "comparison_type": "AbsoluteDateDifferenceAtThresholds",
            "column": "dob",
            "params": {"datetime_metrics": ["year') OR 1=1 --"]},
        },
        {
            "comparison_type": "ForenameSurnameComparison",
            "column": "fn",
            "params": {"surname_col_name": "sn; DROP TABLE x"},
        },
    ]
    for bad_req in injected_cases:
        bad_resp = await client.post("/api/v1/comparisons/compile", json=bad_req)
        assert bad_resp.status_code == 422
        assert bad_resp.json()["code"] in ("COMPARISON_COMPILATION_ERROR", "INVALID_COMPARISON_CONFIG")


@pytest.mark.asyncio
async def test_all_19_palette_comparators_round_trip_and_tf_preservation(client: AsyncClient) -> None:
    """Verify all 19 palette comparators validate as ComparisonConfig and round-trip through PUT, GET, and settings-json preserving TF columns."""
    pal_names = [c["name"] for c in (await client.get("/api/v1/comparisons/palette")).json()["comparisons"]]
    assert len(pal_names) == 19

    for cname in pal_names:
        comp_res = await client.post(
            "/api/v1/comparisons/compile",
            json={"comparison_type": cname, "column": "first_name", "partner_column": "surname"},
        )
        assert comp_res.status_code == 200, f"Compile failed for {cname}: {comp_res.text}"
        compiled = comp_res.json()
        cfg = ComparisonConfig.model_validate(compiled)
        put_res = await client.put("/api/v1/comparisons", json=[compiled])
        assert put_res.status_code == 200, f"PUT failed for {cname}: {put_res.text}"
        get_res = await client.get("/api/v1/comparisons")
        assert get_res.status_code == 200
        assert len(get_res.json()) == 1
        assert get_res.json()[0]["output_column_name"] == cfg.output_column_name
        settings_res = await client.get("/api/v1/comparisons/settings-json")
        assert settings_res.status_code == 200, f"settings-json failed for {cname}: {settings_res.text}"
        assert len(settings_res.json()["comparisons"]) == 1

    fs_compiled = (
        await client.post(
            "/api/v1/comparisons/compile",
            json={
                "comparison_type": "ForenameSurnameComparison",
                "column": "first_name",
                "partner_column": "surname",
                "params": {"forename_surname_concat_col_name": "first_name_surname"},
            },
        )
    ).json()
    assert (await client.put("/api/v1/comparisons", json=[fs_compiled])).status_code == 200
    fs_saved = (await client.get("/api/v1/comparisons")).json()[0]
    fs_settings = (await client.get("/api/v1/comparisons/settings-json")).json()["comparisons"][0]
    assert {
        lv.get("tf_adjustment_column") for lv in fs_saved["comparison_levels"] if lv.get("tf_adjustment_column")
    } == {"first_name", "surname", "first_name_surname"}
    assert {
        lv.get("tf_adjustment_column") for lv in fs_settings["comparison_levels"] if lv.get("tf_adjustment_column")
    } == {"first_name", "surname", "first_name_surname"}


@pytest.mark.asyncio
async def test_tf_adjustment_column_validation_and_disable_exact_match_detection(client: AsyncClient) -> None:
    """Verify tf_adjustment_column SAFE_IDENTIFIER_REGEX validation, unquoting, and fuzzy-level TF with disable_tf_exact_match_detection."""
    payload = [
        {
            "output_column_name": "first_name",
            "comparison_levels": [
                {
                    "sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                    "is_null_level": True,
                    "label_for_charts": "Null",
                },
                {
                    "sql_condition": 'jaro_winkler_similarity("first_name_l", "first_name_r") >= 0.92',
                    "label_for_charts": "JW >= 0.92",
                    "tf_adjustment": True,
                    "tf_adjustment_column": '"first_name"',
                    "disable_tf_exact_match_detection": True,
                    "m_probability": 0.85,
                    "u_probability": 0.02,
                },
                {"sql_condition": "ELSE", "label_for_charts": "Else"},
            ],
        }
    ]
    put_res = await client.put("/api/v1/comparisons", json=payload)
    assert put_res.status_code == 200
    assert put_res.json()[0]["comparison_levels"][1]["tf_adjustment_column"] == "first_name"
    settings_lvl = (await client.get("/api/v1/comparisons/settings-json")).json()["comparisons"][0][
        "comparison_levels"
    ][1]
    assert settings_lvl["tf_adjustment_column"] == "first_name"
    assert settings_lvl["disable_tf_exact_match_detection"] is True

    for bad_tf in ("surname; DROP TABLE x", "bad col", ""):
        bad_payload = [
            {
                "output_column_name": "first_name",
                "comparison_levels": [
                    {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"first_name_l" = "first_name_r"', "tf_adjustment_column": bad_tf},
                    {"sql_condition": "ELSE"},
                ],
            }
        ]
        bad_put = await client.put("/api/v1/comparisons", json=bad_payload)
        assert bad_put.status_code == 422
        assert bad_put.json()["code"] == "INVALID_COMPARISON_CONFIG"
        with pytest.raises(ValueError, match="tf_adjustment_column"):
            compile_settings_dict({"link_type": "dedupe_only", "comparisons": bad_payload})


@pytest.mark.asyncio
async def test_non_varchar_date_and_bigint_compile_and_linker_predict(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify DATE and BIGINT columns compile via /compile DESCRIBE lookup and execute Splink Linker predict() without Binder Error."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE typed_src (unique_id INT, dob DATE, transaction_date DATE, postcode BIGINT, alt_code BIGINT); "
        "INSERT INTO typed_src VALUES "
        "(1, DATE '1990-01-01', DATE '2024-01-10', 10001, 10001), "
        "(2, DATE '1990-01-02', DATE '2024-01-12', 10002, 10001), "
        "(3, NULL, NULL, NULL, NULL);"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "typed_src"}], "link_mode": "dedupe"}
    )
    con.execute("CREATE OR REPLACE VIEW src_typed_src AS SELECT * FROM typed_src")

    cases: tuple[tuple[str, str, str | None, dict[str, Any]], ...] = (
        ("DateOfBirthComparison", "dob", None, {}),
        ("AbsoluteDateDifferenceAtThresholds", "transaction_date", None, {"thresholds": [30]}),
        (
            "DamerauLevenshteinAtThresholds",
            "dob",
            None,
            {"distance_thresholds": [1, 2], "term_frequency_adjustments": True},
        ),
        (
            "DamerauLevenshteinAtThresholds",
            "postcode",
            None,
            {"distance_thresholds": [1, 2], "term_frequency_adjustments": True},
        ),
        ("PostcodeComparison", "postcode", None, {"term_frequency_adjustments": True}),
        ("NameComparison", "postcode", None, {}),
        ("EmailComparison", "postcode", None, {}),
        ("ForenameSurnameComparison", "postcode", "alt_code", {}),
    )
    for ctype, col, partner, params in cases:
        payload: dict[str, Any] = {"comparison_type": ctype, "column": col, "params": params}
        if partner:
            payload["partner_column"] = partner
        res = await client.post("/api/v1/comparisons/compile", json=payload)
        assert res.status_code == 200, f"Compile failed for {ctype} on {col}: {res.text}"
        compiled = res.json()
        assert compiled["output_column_name"] == (f"{col}_{partner}" if partner else col)
        sd = compile_settings_dict(
            {"link_type": "dedupe_only", "comparisons": [compiled], "blocking_rules": ["l.unique_id != r.unique_id"]}
        )
        rows = create_splink_linker(con, "src_typed_src", sd).inference.predict().as_duckdbpyrelation().fetchall()
        assert len(rows) == 3

    tx_cmp = next(
        c
        for c in _PRESET_CONFIGS["transactions_origin_destination"]["comparisons"]
        if c["output_column_name"] == "transaction_date"
    )
    assert any("abs(date_diff(" in lv["sql_condition"] for lv in tx_cmp["comparison_levels"])


@pytest.mark.asyncio
async def test_custom_preset_non_empty_guard_tf_invalidation_and_sampled_suggestions(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify custom preset 409 guard, TF cache invalidation on re-ingest/remap, and >1M sampled blocking suggestions."""
    occupied = tmp_path / "occupied_preset"
    occupied.mkdir()
    (occupied / "existing.txt").write_text("keep", encoding="utf-8")
    r_409 = await client.post(
        "/api/v1/projects/datasets/fake_1000/load",
        params={"create_or_switch": "true"},
        json={"create_or_switch": True, "path": str(occupied)},
    )
    assert r_409.status_code == 409
    assert r_409.json()["code"] == "PROJECT_DIR_NOT_EMPTY"
    assert (occupied / "existing.txt").read_text(encoding="utf-8") == "keep"

    con = temp_project_store.get_duckdb_connection()
    temp_project_store.cache_dir.mkdir(parents=True, exist_ok=True)
    steps: tuple[Callable[[], object], ...] = (
        lambda: _invalidate_source_caches(temp_project_store, con, "s1"),
        lambda: refresh_mapped_source_views(temp_project_store, [{"name": "s1", "mapping": {"raw_a": "canon_a"}}]),
    )
    for step_fn in steps:
        con.execute("CREATE OR REPLACE TABLE tf_first_name (first_name VARCHAR, tf_first_name DOUBLE)")
        tf_pq = temp_project_store.cache_dir / "tf_first_name.parquet"
        tf_pq.write_bytes(b"stub")
        src_pq = temp_project_store.sources_dir / "s1.parquet"
        if not src_pq.exists():
            src_pq.parent.mkdir(parents=True, exist_ok=True)
            con.execute(f"COPY (SELECT 1 AS unique_id, 'x' AS raw_a) TO {sql_str(src_pq.as_posix())} (FORMAT PARQUET)")
        step_fn()
        assert not table_exists(con, "tf_first_name")
        assert not tf_pq.exists()

    con.execute("CREATE TABLE sug_big AS SELECT range AS unique_id, (range % 50)::VARCHAR AS k FROM range(2000)")
    with patch("fused_engine.api.routers.blocking.count_table_rows", return_value=2_000_000):
        est_a = estimate_suggestion_pairs(con, ["sug_big"], ["k"], "dedupe_only", [{"k": "k"}], seed=7)
        est_b = estimate_suggestion_pairs(con, ["sug_big"], ["k"], "dedupe_only", [{"k": "k"}], seed=7)
    assert est_a == est_b
    assert est_a > 0
    assert est_a % 400 == 0
    con.execute("CREATE TABLE sug_big_r AS SELECT range AS unique_id, (range % 50)::VARCHAR AS k FROM range(2000)")
    with patch("fused_engine.api.routers.blocking.count_table_rows", return_value=2_000_000):
        est_link = estimate_suggestion_pairs(
            con, ["sug_big", "sug_big_r"], ["k"], "link_only", [{"k": "k"}, {"k": "k"}], seed=7
        )
    assert est_link > 0
    assert est_link % 400 == 0


def test_jaccard_empty_string_null_hoisting_and_symmetric_preset_amount(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify hoist_sentinel_null_level guards empty strings on jaccard without jaccard=-100 and presets.py amount is symmetric."""
    jac_cfg = hoist_sentinel_null_level(
        {
            "output_column_name": "addr",
            "comparison_levels": [
                {
                    "sql_condition": '"addr_l" IS NULL OR "addr_r" IS NULL',
                    "is_null_level": True,
                    "label_for_charts": "Null",
                },
                {"sql_condition": '"addr_l" = "addr_r"', "label_for_charts": "Exact"},
                {"sql_condition": 'jaccard("addr_l", "addr_r") >= 0.8', "label_for_charts": "Jaccard >= 0.8"},
                {"sql_condition": "ELSE", "label_for_charts": "Else"},
            ],
        }
    )
    null_sql = jac_cfg.comparison_levels[0].sql_condition
    assert "jaccard(" not in null_sql.lower()
    assert 'length("addr_l") = 0' in null_sql
    assert 'length("addr_r") = 0' in null_sql

    ephemeral_duckdb_con.execute(
        "CREATE TABLE jac_emp (unique_id INT, addr VARCHAR); INSERT INTO jac_emp VALUES (1, ''), (2, ''), (3, 'Main St');"
    )
    sd = compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [jac_cfg.model_dump()],
            "blocking_rules": ["l.unique_id < r.unique_id"],
        }
    )
    rows = (
        create_splink_linker(ephemeral_duckdb_con, "jac_emp", sd).inference.predict().as_duckdbpyrelation().fetchall()
    )
    assert len(rows) == 3

    amt_cmp = next(
        c
        for c in _PRESET_CONFIGS["transactions_origin_destination"]["comparisons"]
        if c["output_column_name"] == "amount"
    )
    lvl_12 = next(lv["sql_condition"] for lv in amt_cmp["comparison_levels"] if "0.12" in lv["sql_condition"])
    fwd = ephemeral_duckdb_con.execute(f"SELECT {lvl_12} FROM (SELECT 100.0 AS amount_l, 88.5 AS amount_r)").fetchone()
    rev = ephemeral_duckdb_con.execute(f"SELECT {lvl_12} FROM (SELECT 88.5 AS amount_l, 100.0 AS amount_r)").fetchone()
    assert fwd == (True,)
    assert rev == (True,)

    cast_jw_cfg = hoist_sentinel_null_level(
        {
            "output_column_name": "zip",
            "comparison_levels": [
                {
                    "sql_condition": '"zip_l" IS NULL OR "zip_r" IS NULL',
                    "is_null_level": True,
                    "label_for_charts": "Null",
                },
                {
                    "sql_condition": 'jaro_winkler_similarity(CAST("zip_l" AS VARCHAR), CAST("zip_r" AS VARCHAR)) >= 0.9',
                    "label_for_charts": "JW >= 0.9",
                },
                {"sql_condition": "ELSE", "label_for_charts": "Else"},
            ],
        }
    )
    assert (
        'jaro_winkler_similarity(CAST("zip_l" AS VARCHAR), CAST("zip_r" AS VARCHAR)) = -100'
        in cast_jw_cfg.comparison_levels[0].sql_condition
    )
    ephemeral_duckdb_con.execute(
        "CREATE TABLE int_zip (unique_id INT, zip INT); INSERT INTO int_zip VALUES (1, 10001), (2, 10002);"
    )
    sd_zip = compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [cast_jw_cfg.model_dump()],
            "blocking_rules": ["l.unique_id < r.unique_id"],
        }
    )
    assert (
        len(
            create_splink_linker(ephemeral_duckdb_con, "int_zip", sd_zip)
            .inference.predict()
            .as_duckdbpyrelation()
            .fetchall()
        )
        == 1
    )

    for raw_null in (
        'jaccard("addr_l", "addr_r") = -100 OR "addr_l" IS NULL OR "addr_r" IS NULL',
        '"addr_l" IS NULL OR jaccard("addr_l", "addr_r") = -100 OR "addr_r" IS NULL',
        '"addr_l" IS NULL OR "addr_r" IS NULL OR jaccard("addr_l", "addr_r") = -100',
    ):
        stripped = hoist_sentinel_null_level(
            {
                "output_column_name": "addr",
                "comparison_levels": [
                    {"sql_condition": raw_null, "is_null_level": True, "label_for_charts": "Null"},
                    {"sql_condition": '"addr_l" = "addr_r"', "label_for_charts": "Exact"},
                    {"sql_condition": "ELSE", "label_for_charts": "Else"},
                ],
            }
        )
        assert stripped.comparison_levels[0].sql_condition == '"addr_l" IS NULL OR "addr_r" IS NULL'
        sd_st = compile_settings_dict(
            {
                "link_type": "dedupe_only",
                "comparisons": [stripped.model_dump()],
                "blocking_rules": ["l.unique_id < r.unique_id"],
            }
        )
        assert (
            len(
                create_splink_linker(ephemeral_duckdb_con, "jac_emp", sd_st)
                .inference.predict()
                .as_duckdbpyrelation()
                .fetchall()
            )
            == 3
        )
