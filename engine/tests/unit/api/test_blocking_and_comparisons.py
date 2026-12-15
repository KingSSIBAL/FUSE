"""Unit tests for Blocking and Comparisons routers (/api/v1/blocking/*, /api/v1/comparisons/*)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

if TYPE_CHECKING:
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore


@pytest.mark.asyncio
async def test_blocking_rules_crud_and_validation(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify GET/PUT /api/v1/blocking/rules, POST /api/v1/blocking/validate, and removal of hidden POST alias."""
    r_get = await client.get("/api/v1/blocking/rules")
    assert r_get.status_code == 200

    rules_payload = [{"id": "r1", "rule_sql": "l.first_name = r.first_name and l.surname = r.surname"}]
    assert (await client.post("/api/v1/blocking/rules", json=rules_payload)).status_code == 405
    r_put = await client.put("/api/v1/blocking/rules", json=rules_payload)
    assert r_put.status_code == 200
    assert r_put.json() == [
        {
            "id": "r1",
            "rule_sql": "l.first_name = r.first_name AND l.surname = r.surname",
            "description": "",
            "enabled": True,
            "arrays_to_explode": None,
        }
    ]
    assert temp_project_store.get_stage_state()["blocking"]["status"] == "done"

    r_val = await client.post("/api/v1/blocking/validate", json={"rule_sql": "l.first_name = r.first_name"})
    assert r_val.status_code == 200
    assert r_val.json() == {
        "valid": True,
        "normalized_rules": ["l.first_name = r.first_name"],
        "error": None,
        "code": None,
    }


@pytest.mark.asyncio
async def test_comparisons_palette_templates_and_compile(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify comparisons palette, templates, strict compile schema, and strict settings-json schema."""
    from fused_engine.schemas.matching_models import (
        BlockingAnalyseResponse,
        ComparisonCompileResponse,
        SplinkSettingsJsonResponse,
    )

    r_pal = await client.get("/api/v1/comparisons/palette")
    assert r_pal.status_code == 200
    assert any(c.get("default_params") for c in r_pal.json()["comparisons"])

    r_temp = await client.get("/api/v1/comparisons/templates")
    assert r_temp.status_code == 200

    comp_def = {
        "output_column_name": "first_name",
        "comparison_levels": [
            {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"first_name_l" = "first_name_r"'},
            {"sql_condition": "ELSE"},
        ],
    }
    r_comp = await client.post("/api/v1/comparisons/compile", json={"comparison": comp_def})
    assert r_comp.status_code == 200
    compiled = ComparisonCompileResponse.model_validate(r_comp.json())
    assert compiled.output_column_name == "first_name"

    r_settings = await client.get("/api/v1/comparisons/settings-json")
    assert r_settings.status_code == 200
    parsed_empty = SplinkSettingsJsonResponse.model_validate(r_settings.json())
    assert parsed_empty.comparisons == []

    assert (await client.put("/api/v1/comparisons", json=[comp_def])).status_code == 200
    r_settings_populated = await client.get("/api/v1/comparisons/settings-json")
    assert r_settings_populated.status_code == 200
    parsed_pop = SplinkSettingsJsonResponse.model_validate(r_settings_populated.json())
    assert len(parsed_pop.comparisons) == 1

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_blk_schema (unique_id INT, first_name VARCHAR); INSERT INTO src_blk_schema VALUES (1, 'Alice'), (2, 'Alice'), (3, 'Bob')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "blk_schema"}], "link_mode": "dedupe_only"}
    )
    r_ana = await client.post(
        "/api/v1/blocking/analyse", json={"rules": [{"id": "r_fn", "rule_sql": "l.first_name = r.first_name"}]}
    )
    assert r_ana.status_code == 200
    ana_model = BlockingAnalyseResponse.model_validate(r_ana.json())
    assert ana_model.total_cartesian_pairs == 3
    assert ana_model.total_possible_pairs == 3
    assert ana_model.cached_pairs_count == 1
    assert ana_model.results[0].cached_pairs_count == 1


@pytest.mark.asyncio
async def test_predict_pool_ready_scopes_to_active_blocking_hash(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify pool readiness scopes to active_blocking_hash when its pairs dir exists on disk."""
    pool_a = temp_project_store.project_dir / "pairs" / "hash_a" / "pool"
    pool_a.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}),
        pool_a / "review_pool_v0002.parquet",
    )
    (temp_project_store.project_dir / "pairs" / "hash_b").mkdir(parents=True, exist_ok=True)

    cfg = temp_project_store.read_config()
    temp_project_store.write_config({**cfg, "active_blocking_hash": "hash_b", "active_model_version": "v0002"})
    r_b = await client.get("/api/v1/predict/status")
    assert r_b.status_code == 200
    assert r_b.json()["pool_ready"] is False

    temp_project_store.write_config({**cfg, "active_blocking_hash": "hash_a", "active_model_version": "v0002"})
    r_a = await client.get("/api/v1/predict/status")
    assert r_a.status_code == 200
    assert r_a.json()["pool_ready"] is True

    temp_project_store.write_config({**cfg, "active_blocking_hash": "hash_missing", "active_model_version": "v0002"})
    r_missing = await client.get("/api/v1/predict/status")
    assert r_missing.status_code == 200
    assert r_missing.json()["pool_ready"] is False


@pytest.mark.asyncio
async def test_comparisons_palette_exact_default_params(client: AsyncClient) -> None:
    """Verify GET /api/v1/comparisons/palette returns exact default_params for all built-in comparisons."""
    resp = await client.get("/api/v1/comparisons/palette")
    assert resp.status_code == 200
    by_name = {c["name"]: c["default_params"] for c in resp.json()["comparisons"]}
    expected: dict[str, dict[str, object]] = {
        "ExactMatch": {"term_frequency_adjustments": False},
        "LevenshteinAtThresholds": {"distance_thresholds": [1, 2]},
        "DamerauLevenshteinAtThresholds": {"distance_thresholds": [1, 2]},
        "JaroAtThresholds": {"score_thresholds": [0.9, 0.7]},
        "JaroWinklerAtThresholds": {"score_thresholds": [0.92, 0.88]},
        "JaccardAtThresholds": {"score_thresholds": [0.9, 0.7]},
        "PairwiseStringDistanceFunctionAtThresholds": {
            "distance_function_name": "levenshtein",
            "distance_thresholds": [1, 2],
        },
        "DistanceFunctionAtThresholds": {"distance_function_name": "jaro_winkler_similarity", "thresholds": [0.9, 0.8]},
        "ArrayIntersectAtSizes": {"size_thresholds": [1]},
        "AbsoluteDateDifferenceAtThresholds": {"thresholds": [30], "metrics": ["day"]},
        "AbsoluteTimeDifferenceAtThresholds": {"thresholds": [60, 3600], "metrics": ["second", "second"]},
        "DistanceInKMAtThresholds": {"km_thresholds": [5, 25]},
        "CustomComparison": {},
        "NameComparison": {"jaro_winkler_thresholds": [0.92, 0.88, 0.7]},
        "ForenameSurnameComparison": {"jaro_winkler_thresholds": [0.92, 0.88]},
        "DateOfBirthComparison": {"datetime_thresholds": [1, 1, 10], "datetime_metrics": ["month", "year", "year"]},
        "EmailComparison": {},
        "PostcodeComparison": {"km_thresholds": [1, 10, 100]},
        "CosineSimilarityAtThresholds": {"score_thresholds": [0.9, 0.8, 0.7]},
    }
    assert by_name == expected


@pytest.mark.asyncio
async def test_comparisons_put_validation_normalization_and_stage_invalidation(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify PUT /api/v1/comparisons validation errors, tf unquoting, description handling, and stage invalidation."""
    temp_project_store.mark_stage_done("training")
    valid_comp = {
        "output_column_name": "first_name",
        "comparison_description": "",
        "comparison_levels": [
            {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"first_name_l" = "first_name_r"', "tf_adjustment_column": '"first_name"'},
            {"sql_condition": "ELSE"},
        ],
    }
    r_put = await client.put("/api/v1/comparisons", json=[valid_comp])
    assert r_put.status_code == 200
    saved = r_put.json()
    assert saved[0]["comparison_levels"][1]["tf_adjustment_column"] == "first_name"
    assert (await client.get("/api/v1/comparisons")).json() == saved
    stages = temp_project_store.get_stage_state()
    assert stages["comparisons"]["status"] == "done"
    assert stages["training"]["status"] == "stale"

    temp_project_store.mark_stage_done("training")
    assert (await client.put("/api/v1/comparisons", json=[])).status_code == 200
    assert temp_project_store.get_stage_state()["training"]["status"] == "stale"

    bad_sql_lvl2 = {
        "output_column_name": "first_name",
        "comparison_levels": [
            {"sql_condition": '"first_name_l" = "first_name_r"'},
            {"sql_condition": "DROP TABLE src_people"},
        ],
    }
    r_ro = await client.put("/api/v1/comparisons", json=[bad_sql_lvl2])
    assert r_ro.status_code == 422
    assert r_ro.json()["code"] == "INVALID_COMPARISON_SQL"
    assert "level 2" in r_ro.json()["detail"]

    bad_syntax = {
        "output_column_name": "first_name",
        "comparison_levels": [{"sql_condition": "((("}, {"sql_condition": "ELSE"}],
    }
    r_val = await client.put("/api/v1/comparisons", json=[bad_syntax])
    assert r_val.status_code == 422
    assert r_val.json()["code"] == "INVALID_COMPARISON_SQL"
    assert "level 1" in r_val.json()["detail"]

    bad_empty_name = {
        "output_column_name": "",
        "comparison_levels": [{"sql_condition": '"a_l" = "a_r"'}, {"sql_condition": "ELSE"}],
    }
    r_cfg = await client.put("/api/v1/comparisons", json=[bad_empty_name])
    assert r_cfg.status_code == 422
    assert r_cfg.json()["code"] == "INVALID_COMPARISON_CONFIG"
    assert "<unknown>" in r_cfg.json()["detail"]


@pytest.mark.asyncio
async def test_comparisons_compile_column_types_kwargs_and_errors(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify POST /api/v1/comparisons/compile column type injection, partner kwargs, and 422 error cases."""
    from types import SimpleNamespace
    from unittest.mock import patch

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, code VARCHAR, age VARCHAR, zip VARCHAR)")
    con.execute("CREATE TABLE src_b (unique_id INT, code VARCHAR, age BIGINT, surname_num BIGINT)")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}, {"name": "b"}], "link_mode": "link_only"}
    )

    r_jw = await client.post(
        "/api/v1/comparisons/compile",
        json={"comparison_type": "JaroWinklerAtThresholds", "column": "AGE", "params": {"score_thresholds": [0.9]}},
    )
    assert r_jw.status_code == 200
    assert any("CAST" in lv["sql_condition"] for lv in r_jw.json()["comparison_levels"])

    r_fs = await client.post(
        "/api/v1/comparisons/compile",
        json={
            "comparison_type": "ForenameSurnameComparison",
            "column": "code",
            "partner_column": "ignored_partner",
            "params": {"surname_col": "SURNAME_NUM"},
        },
    )
    assert r_fs.status_code == 200
    assert any(
        "surname_num" in lv["sql_condition"].lower() and "CAST" in lv["sql_condition"]
        for lv in r_fs.json()["comparison_levels"]
    )

    r_fs_partner = await client.post(
        "/api/v1/comparisons/compile",
        json={"comparison_type": "ForenameSurnameComparison", "column": "code", "partner_column": "zip"},
    )
    assert r_fs_partner.status_code == 200
    assert any("zip" in lv["sql_condition"].lower() for lv in r_fs_partner.json()["comparison_levels"])

    r_km = await client.post(
        "/api/v1/comparisons/compile",
        json={
            "comparison_type": "DistanceInKMAtThresholds",
            "column": "lat",
            "partner_column": "lon",
            "params": {"km_thresholds": [5]},
        },
    )
    assert r_km.status_code == 200
    assert any("lon_l" in lv["sql_condition"] for lv in r_km.json()["comparison_levels"])

    r_pc = await client.post(
        "/api/v1/comparisons/compile",
        json={
            "comparison_type": "PostcodeComparison",
            "column": "zip",
            "partner_column": "lon",
            "params": {"lat_col": "lat", "long_col": None, "km_thresholds": [5]},
        },
    )
    assert r_pc.status_code == 200
    assert not any("lon_l" in lv["sql_condition"] for lv in r_pc.json()["comparison_levels"])

    r_pc_ok = await client.post(
        "/api/v1/comparisons/compile",
        json={
            "comparison_type": "PostcodeComparison",
            "column": "zip",
            "partner_column": "lon",
            "params": {"lat_col": "lat", "km_thresholds": [5]},
        },
    )
    assert r_pc_ok.status_code == 200
    assert any("lon_l" in lv["sql_condition"] for lv in r_pc_ok.json()["comparison_levels"])

    r_cust = await client.post(
        "/api/v1/comparisons/compile", json={"comparison_type": "CustomComparison", "column": "code"}
    )
    assert r_cust.status_code == 200
    assert r_cust.json()["comparison_levels"][0]["is_null_level"] is True

    for bad_payload in (
        {"comparison_type": "ExactMatch", "column": "   "},
        {"comparison_type": "ExactMatch", "column": "bad;col"},
        {"comparison_type": "DistanceInKMAtThresholds", "column": "lat", "params": {"long_col": "bad;col"}},
    ):
        r_bad = await client.post("/api/v1/comparisons/compile", json=bad_payload)
        assert r_bad.status_code == 422
        assert r_bad.json()["code"] == "INVALID_COMPARISON_CONFIG"

    r_unk = await client.post(
        "/api/v1/comparisons/compile", json={"comparison_type": "NoSuchComparisonType", "column": "code"}
    )
    assert r_unk.status_code == 422
    assert r_unk.json()["code"] == "COMPARISON_COMPILATION_ERROR"

    stub_cmp = SimpleNamespace(
        create_comparison_dict=lambda _eng: {
            "output_column_name": "",
            "comparison_description": None,
            "comparison_levels": [{"sql_condition": '"code_l" = "code_r"'}, {"sql_condition": "ELSE"}],
        }
    )
    with patch("fused_engine.api.routers.comparisons.build_splink_comparison", return_value=stub_cmp):
        r_fallback = await client.post(
            "/api/v1/comparisons/compile", json={"comparison_type": "ExactMatch", "column": "code"}
        )
    assert r_fallback.status_code == 200
    assert r_fallback.json()["output_column_name"] == "code"
    assert r_fallback.json()["comparison_description"] == ""


@pytest.mark.asyncio
async def test_comparisons_settings_json_empty_sources_and_error(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /api/v1/comparisons/settings-json link_type fallback and 422 compilation error."""
    temp_project_store.write_config({"sources": None, "link_mode": None, "link_type": "link_only", "comparisons": []})
    r_empty = await client.get("/api/v1/comparisons/settings-json")
    assert r_empty.status_code == 200
    assert r_empty.json()["link_type"] == "link_only"

    temp_project_store.write_config({"sources": None, "comparisons": []})
    r_def = await client.get("/api/v1/comparisons/settings-json")
    assert r_def.status_code == 200
    assert r_def.json()["link_type"] == "dedupe_only"

    temp_project_store.write_config({"sources": [{"name": "a"}], "link_mode": "link_only", "comparisons": []})
    r_one = await client.get("/api/v1/comparisons/settings-json")
    assert r_one.status_code == 200
    assert r_one.json()["link_type"] == "dedupe_only"

    temp_project_store.write_config(
        {"sources": [{"name": "a"}], "comparisons": [{"output_column_name": "", "comparison_levels": []}]}
    )
    r_err = await client.get("/api/v1/comparisons/settings-json")
    assert r_err.status_code == 422
    assert r_err.json()["code"] == "SETTINGS_COMPILATION_ERROR"


@pytest.mark.asyncio
async def test_comparisons_lookup_column_type_and_compile_kwargs_branches(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify _lookup_column_type exact match/none store and _build_compile_kwargs partner/custom guards."""
    from unittest.mock import patch

    import fused_engine.api.routers.comparisons as cmp_mod

    with patch.object(cmp_mod, "get_optional_store", return_value=None):
        assert cmp_mod._lookup_column_type("mmm") is None

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_t (aaa INT, mmm VARCHAR, zzz INT)")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "t"}]})

    assert cmp_mod._lookup_column_type("mmm") == "VARCHAR"
    assert cmp_mod._lookup_column_type("aaa") == "INTEGER"

    r_str = await client.post(
        "/api/v1/comparisons/compile",
        json={"comparison_type": "JaroWinklerAtThresholds", "column": "mmm", "params": {"score_thresholds": [0.9]}},
    )
    assert r_str.status_code == 200
    assert not any("CAST" in lv["sql_condition"] for lv in r_str.json()["comparison_levels"])

    kw_km = cmp_mod._build_compile_kwargs("DistanceInKMAtThresholds", "lat", None, {"km_thresholds": [5]})
    assert kw_km == {"km_thresholds": [5], "lat_col": "lat"}
    assert "long_col" not in kw_km

    r_km_nopartner = await client.post(
        "/api/v1/comparisons/compile",
        json={
            "comparison_type": "DistanceInKMAtThresholds",
            "column": "lat",
            "params": {"long_col": "lon", "km_thresholds": [5]},
        },
    )
    assert r_km_nopartner.status_code == 200
    assert any("lon_l" in lv["sql_condition"] for lv in r_km_nopartner.json()["comparison_levels"])

    kw_exact = cmp_mod._build_compile_kwargs("ExactMatch", "code", None, {})
    assert "comparison_levels" not in kw_exact


@pytest.mark.asyncio
async def test_comparisons_description_and_compiled_sql_validation(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify comparison_description forwarding on PUT/compile and SQL validation over compiled levels."""
    from types import SimpleNamespace
    from typing import Any
    from unittest.mock import patch

    from fused_engine.splink_layer.settings import build_splink_comparison as real_build

    del temp_project_store
    seen_descs: list[object] = []

    def _spy_build(comparison_type: str, column_name: str, **kw: Any) -> Any:
        seen_descs.append(kw.get("comparison_description"))
        return real_build(comparison_type, column_name, **kw)

    comp_with_desc = {
        "output_column_name": "first_name",
        "comparison_description": "My custom desc",
        "comparison_levels": [{"sql_condition": '"first_name_l" = "first_name_r"'}, {"sql_condition": "ELSE"}],
    }
    with patch("fused_engine.api.routers.comparisons.build_splink_comparison", side_effect=_spy_build):
        r_put = await client.put("/api/v1/comparisons", json=[comp_with_desc])
        assert r_put.status_code == 200
        r_comp_desc = await client.post("/api/v1/comparisons/compile", json={"comparison": comp_with_desc})
        assert r_comp_desc.status_code == 200
    assert seen_descs == ["My custom desc", "My custom desc", "My custom desc"]

    bad_compiled = SimpleNamespace(
        create_comparison_dict=lambda _eng: {
            "output_column_name": "code",
            "comparison_levels": [{"sql_condition": "DROP TABLE x"}, {"sql_condition": "ELSE"}],
        }
    )
    with patch("fused_engine.api.routers.comparisons.build_splink_comparison", return_value=bad_compiled):
        r_bad_sql = await client.post(
            "/api/v1/comparisons/compile", json={"comparison_type": "ExactMatch", "column": "code"}
        )
    assert r_bad_sql.status_code == 422
    assert r_bad_sql.json()["code"] == "COMPARISON_COMPILATION_ERROR"


@pytest.mark.asyncio
async def test_blocking_rules_validation_or_splitting_and_empty_invalidation(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover blocking rule validation failures, OR splitting with array filtering, and empty-rules downstream invalidation."""
    for bad_sql, exp_code in (
        ("   ", "EMPTY_BLOCKING_RULE"),
        ("1 = 1", "BLOCKING_NO_EQUI_JOIN"),
        ("(((", "INVALID_BLOCKING_RULE"),
    ):
        r_v = await client.post("/api/v1/blocking/validate", json={"rule_sql": bad_sql})
        assert r_v.status_code == 200
        assert r_v.json()["valid"] is False
        assert r_v.json()["code"] == exp_code

    for bad_put, exp_code in (
        ([{"id": "empty_r", "rule_sql": "   "}], "INVALID_BLOCKING_RULE"),
        ([{"id": "no_eq", "rule_sql": "1 = 1"}], "BLOCKING_NO_EQUI_JOIN"),
    ):
        r_err = await client.put("/api/v1/blocking/rules", json=bad_put)
        assert r_err.status_code == 400
        assert r_err.json()["code"] == exp_code

    # Empty rules before blocking is done: invalidates downstream predict without marking blocking done
    temp_project_store.mark_stage_done("predict")
    r_clear = await client.put("/api/v1/blocking/rules", json=[])
    assert r_clear.status_code == 200
    assert r_clear.json() == []
    st_after_clear = temp_project_store.get_stage_state()
    assert st_after_clear["predict"]["status"] == "stale"
    assert st_after_clear["blocking"]["status"] != "done"

    r_or = await client.put(
        "/api/v1/blocking/rules",
        json=[
            {"id": "or_r", "rule_sql": "l.first_name = r.first_name OR l.tags = r.tags", "arrays_to_explode": ["tags"]}
        ],
    )
    assert r_or.status_code == 200
    assert [r["id"] for r in r_or.json()] == ["or_r_1", "or_r_2"]
    assert r_or.json()[0]["arrays_to_explode"] == []
    assert r_or.json()[1]["arrays_to_explode"] == ["tags"]

    # Non-empty save marks blocking done AND invalidates downstream predict
    temp_project_store.mark_stage_done("predict")
    r_nonempty = await client.put(
        "/api/v1/blocking/rules", json=[{"id": "r_done", "rule_sql": "l.first_name = r.first_name"}]
    )
    assert r_nonempty.status_code == 200
    st_after_save = temp_project_store.get_stage_state()
    assert st_after_save["blocking"]["status"] == "done"
    assert st_after_save["predict"]["status"] == "stale"


@pytest.mark.asyncio
async def test_blocking_suggestions_single_multi_sampled_and_error_guards(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover GET /blocking/suggestions across empty, 1-col, 2-col, and 3-table/3-col common-column estimation."""
    assert (await client.get("/api/v1/blocking/suggestions")).json() == []

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_s1 (unique_id INT, fn VARCHAR, cluster_lbl VARCHAR); INSERT INTO src_s1 VALUES (1, 'A', 'c1'), (2, 'A', 'c1')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "truth_col": "cluster_lbl",
            "sources": ["not_a_dict", {"name": "s1"}],
            "link_mode": "dedupe_only",
        }
    )
    r_1col = await client.get("/api/v1/blocking/suggestions")
    assert r_1col.status_code == 200
    assert r_1col.json() == [{"rule_sql": 'l."fn" = r."fn"', "description": "Exact match on fn", "estimated_pairs": 1}]

    # 2 tables with differing columns (only_s1 FIRST) verify len(tbls) > 1 (vs < 1 / > 2) and 2-col suggestion count
    con.execute("CREATE TABLE src_s1_2c (unique_id INT, only_s1 VARCHAR, fn VARCHAR, sn VARCHAR)")
    con.execute("INSERT INTO src_s1_2c VALUES (1, 'u', 'A', 'X'), (2, 'u', 'A', 'Y')")
    con.execute("CREATE TABLE src_s2_2c (unique_id INT, fn VARCHAR, sn VARCHAR, only_s2 VARCHAR)")
    con.execute("INSERT INTO src_s2_2c VALUES (10, 'A', 'X', 'u'), (11, 'B', 'Y', 'v')")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "s1_2c"}, {"name": "s2_2c"}],
            "link_mode": "link_only",
        }
    )
    r_2c = await client.get("/api/v1/blocking/suggestions")
    assert r_2c.status_code == 200
    assert [(s["rule_sql"], s["estimated_pairs"]) for s in r_2c.json()] == [
        ('l."fn" = r."fn" AND l."sn" = r."sn"', 1),
        ('l."fn" = r."fn"', 2),
        ('l."sn" = r."sn"', 2),
    ]

    # 3 tables with asymmetric extra columns, differing col order on ALL 3 tables, and city differing on (A, X)
    con.execute(
        "CREATE TABLE src_s2 (unique_id INT, sn VARCHAR, fn VARCHAR, city VARCHAR, only_s2 VARCHAR); "
        "INSERT INTO src_s2 VALUES (10, 'X', 'A', 'SF', 'u'), (11, 'Y', 'B', 'LA', 'v')"
    )
    con.execute(
        "CREATE TABLE src_s3 (unique_id INT, city VARCHAR, sn VARCHAR, fn VARCHAR); "
        "INSERT INTO src_s3 VALUES (20, 'NY', 'X', 'A')"
    )
    con.execute(
        "DROP TABLE src_s1; CREATE TABLE src_s1 (unique_id INT, fn VARCHAR, sn VARCHAR, city VARCHAR, only_s1 VARCHAR); "
        "INSERT INTO src_s1 VALUES (1, 'A', 'X', 'NY', 'p'), (2, 'A', 'Y', 'NY', 'q')"
    )
    for mode, exp_all in (
        (
            "link_only",
            [
                ('l."fn" = r."fn" AND l."sn" = r."sn"', "Exact match on fn and sn", 3),
                ('l."fn" = r."fn"', "Exact match on fn", 5),
                ('l."sn" = r."sn"', "Exact match on sn", 4),
            ],
        ),
        (
            "link_and_dedupe",
            [
                ('l."fn" = r."fn" AND l."sn" = r."sn"', "Exact match on fn and sn", 3),
                ('l."fn" = r."fn"', "Exact match on fn", 6),
                ('l."sn" = r."sn"', "Exact match on sn", 4),
            ],
        ),
    ):
        temp_project_store.write_config(
            {
                **temp_project_store.read_config(),
                "sources": [{"name": "s1"}, {"name": "s2"}, {"name": "s3"}],
                "link_mode": mode,
            }
        )
        r_ms = await client.get("/api/v1/blocking/suggestions")
        assert r_ms.status_code == 200
        assert [(s["rule_sql"], s["description"], s["estimated_pairs"]) for s in r_ms.json()] == exp_all


@pytest.mark.asyncio
async def test_blocking_suggestions_sampled_dedupe_exclusion_and_errors(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover >1M sampled estimation, source-level unique_id_col/truth_col exclusion, and 0-pair count."""
    from unittest.mock import patch

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_ex (custom_uid INT, custom_truth VARCHAR, fn VARCHAR)")
    con.execute("INSERT INTO src_ex VALUES (1, 't1', 'A'), (2, 't1', 'B')")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "ex", "unique_id_col": "custom_uid", "truth_col": "custom_truth"}],
            "link_mode": "dedupe_only",
        }
    )
    r_ex = await client.get("/api/v1/blocking/suggestions")
    assert r_ex.status_code == 200
    assert r_ex.json() == [{"rule_sql": 'l."fn" = r."fn"', "description": "Exact match on fn", "estimated_pairs": 0}]

    # 200-row tables with 99 matching rows -> unsampled = 9801 (% 400 != 0), sampled % 400 == 0 != 9801
    con.execute(
        "CREATE TABLE src_s1 AS SELECT i AS unique_id, CASE WHEN i <= 99 THEN 'Same' ELSE 'U' || i END AS fn, 'City' AS sn FROM range(1, 201) t(i)"
    )
    con.execute(
        "CREATE TABLE src_s2 AS SELECT i + 1000 AS unique_id, CASE WHEN i <= 99 THEN 'Same' ELSE 'V' || i END AS fn, 'City' AS sn FROM range(1, 201) t(i)"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "s1"}, {"name": "s2"}], "link_mode": "link_only"}
    )
    with patch("fused_engine.api.routers.blocking.count_table_rows", return_value=1_000_000):
        r_exact = await client.get("/api/v1/blocking/suggestions")
        assert r_exact.status_code == 200
        assert r_exact.json()[0]["estimated_pairs"] == 9801

    with (
        patch("fused_engine.api.routers.blocking.count_table_rows", return_value=1_000_001),
        patch("fused_engine.api.routers.blocking.compute_total_possible_pairs", return_value=1_000_000),
    ):
        for mode, unsampled_val in (("dedupe_only", 4851), ("link_only", 9801), ("link_and_dedupe", 19503)):
            temp_project_store.write_config(
                {**temp_project_store.read_config(), "sources": [{"name": "s1"}, {"name": "s2"}], "link_mode": mode}
            )
            r_smp = await client.get("/api/v1/blocking/suggestions")
            assert r_smp.status_code == 200
            est = r_smp.json()[0]["estimated_pairs"]
            assert 0 < est < 1_000_000
            assert est % 400 == 0
            assert est != unsampled_val

    with (
        patch("fused_engine.api.routers.blocking.count_table_rows", return_value=1_000_001),
        patch("fused_engine.api.routers.blocking.compute_total_possible_pairs", return_value=123),
    ):
        r_capped = await client.get("/api/v1/blocking/suggestions")
        assert r_capped.status_code == 200
        assert r_capped.json()[0]["estimated_pairs"] == 123


@pytest.mark.asyncio
async def test_blocking_suggestions_dedupe_two_tables_and_error_guards(
    client: AsyncClient, temp_project_store: ProjectStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Cover dedupe_only 2-table suggestion scoping and 422/HTTPException error guards."""
    import logging
    from unittest.mock import patch

    from fastapi import HTTPException

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_s1 AS SELECT i AS unique_id, CASE WHEN i <= 99 THEN 'Same' ELSE 'U' || i END AS fn, 'City' AS sn FROM range(1, 201) t(i)"
    )

    # 2 tables with link_mode='dedupe_only' via resolve_input_tables must only estimate table 0 (4851, not 4851 + 190)
    # Distinct casing ('FN') & non-zero matches in s3_ded kill ReplaceOrWithAnd#0 and col_maps[0]->[-1]
    con.execute(
        "CREATE TABLE src_s3_ded AS SELECT i + 2000 AS unique_id, 'Same' AS \"FN\", 'City' AS sn FROM range(1, 21) t(i)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "s1"}, {"name": "s3_ded"}],
            "link_mode": "dedupe_only",
        }
    )
    with patch(
        "fused_engine.api.routers.blocking.resolve_input_tables", return_value={"s1": "src_s1", "s3_ded": "src_s3_ded"}
    ):
        r_ded2 = await client.get("/api/v1/blocking/suggestions")
        assert r_ded2.status_code == 200
        assert r_ded2.json()[0]["estimated_pairs"] == 4851
        with patch("fused_engine.api.routers.blocking.count_table_rows", return_value=1_000_001):
            r_ded2_smp = await client.get("/api/v1/blocking/suggestions")
            assert r_ded2_smp.status_code == 200
            assert r_ded2_smp.json()[0]["estimated_pairs"] > 0

    # Disjoint table s3_disj in dedupe_only sampled=True kills tbls[0]->tbls[-1] on line 82
    con.execute(
        "CREATE TABLE src_s3_disj AS SELECT i + 3000 AS unique_id, 'Disj' || i AS fn, 'City' AS sn FROM range(1, 21) t(i)"
    )
    with (
        patch(
            "fused_engine.api.routers.blocking.resolve_input_tables",
            return_value={"s1": "src_s1", "s3_disj": "src_s3_disj"},
        ),
        patch("fused_engine.api.routers.blocking.count_table_rows", return_value=1_000_001),
    ):
        r_disj_smp = await client.get("/api/v1/blocking/suggestions")
        assert r_disj_smp.status_code == 200
        assert r_disj_smp.json()[0]["estimated_pairs"] > 0

    with (
        caplog.at_level(logging.WARNING, logger="fused_engine.api.routers.blocking"),
        patch("fused_engine.api.routers.blocking.resolve_input_tables", side_effect=RuntimeError("sug-boom")),
    ):
        r_err = await client.get("/api/v1/blocking/suggestions")
        assert r_err.status_code == 422
        assert r_err.json()["code"] == "BLOCKING_SUGGESTIONS_FAILED"
        assert any(isinstance(rec.exc_info, tuple) for rec in caplog.records)

    with patch(
        "fused_engine.api.routers.blocking.resolve_input_tables",
        side_effect=HTTPException(status_code=409, detail="busy"),
    ):
        assert (await client.get("/api/v1/blocking/suggestions")).status_code == 409


@pytest.mark.asyncio
async def test_blocking_analyse_or_disabled_skew_cache_sampling_and_errors(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover /blocking/analyse empty/no-tables, OR rules, disabled rules, skew cache & sampling, large-row cap, and errors."""
    from unittest.mock import patch

    from fused_engine.storage.models import BlockingCache

    r_empty = await client.post("/api/v1/blocking/analyse", json={"rules": []})
    assert r_empty.status_code == 200
    assert r_empty.json() == {
        "results": [],
        "cumulative_pair_count": 0,
        "cached_pairs_count": 0,
        "total_possible_pairs": 0,
        "total_cartesian_pairs": 0,
        "chart_spec": None,
    }

    r_no_tbl = await client.post("/api/v1/blocking/analyse", json={"rules": [{"id": "r1", "rule_sql": "l.fn = r.fn"}]})
    assert r_no_tbl.status_code == 422

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, fn VARCHAR, sn VARCHAR)")
    con.executemany(
        "INSERT INTO src_a VALUES (?, ?, ?)",
        [(i, "A" if i <= 4 else f"F{i}", "X" if i % 2 == 0 else f"S{i}") for i in range(1, 13)],
    )
    con.execute(
        "CREATE TABLE src_b (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_b VALUES (100, 'A', 'X'), (101, 'B', 'Y')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}, {"name": "b"}], "link_mode": "link_only"}
    )

    rules_mix = [
        {"id": "r_off", "rule_sql": "l.fn = r.fn", "enabled": False},
        {"id": "r_or1", "rule_sql": "l.fn = r.fn OR l.sn = r.sn", "enabled": True},
        {"id": "r_sn", "rule_sql": "l.sn = r.sn", "enabled": True},
        {"id": "r_or2", "rule_sql": "l.fn = r.fn OR l.sn = r.sn", "enabled": True},
    ]
    r_mix1 = await client.post("/api/v1/blocking/analyse", json={"rules": rules_mix})
    assert r_mix1.status_code == 200
    res1 = r_mix1.json()["results"]
    assert res1[0] == {"rule_id": "r_off", "pair_count": 0, "cached_pairs_count": 0, "skew_estimate": 0.0}
    assert res1[1]["pair_count"] == res1[3]["pair_count"] > 0
    assert res1[1]["skew_estimate"] == pytest.approx(round(7 / 14, 4))
    assert res1[2]["skew_estimate"] == pytest.approx(round(7 / 14, 4))

    # Verify detect_block_skew limit=5 caps stored blocks list at 5 when >=6 distinct block keys exist
    con.execute(
        "CREATE TABLE src_six (unique_id INT, blk VARCHAR); "
        "INSERT INTO src_six SELECT i, 'K' || (i % 6) FROM range(1, 13) t(i)"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "six"}], "link_mode": "dedupe_only"}
    )
    r_six = await client.post(
        "/api/v1/blocking/analyse", json={"rules": [{"id": "r_six", "rule_sql": "l.blk = r.blk"}]}
    )
    assert r_six.status_code == 200
    assert r_six.json()["results"][0]["skew_estimate"] == pytest.approx(0.1667)
    with temp_project_store.get_sqlite_session() as sess:
        from sqlalchemy import select

        rows_bc = list(sess.scalars(select(BlockingCache)))
        assert any(
            isinstance(r.largest_block_json, dict) and len(r.largest_block_json.get("blocks", [])) == 5 for r in rows_bc
        )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}, {"name": "b"}], "link_mode": "link_only"}
    )

    # Second call hits cached skew dict and `if not misses: return cached_skew`
    with patch("fused_engine.api.routers.blocking.detect_block_skew", side_effect=AssertionError("must use cache")):
        r_mix2 = await client.post("/api/v1/blocking/analyse", json={"rules": rules_mix})
    assert r_mix2.status_code == 200
    assert r_mix2.json()["results"] == res1


@pytest.mark.asyncio
async def test_blocking_analyse_skew_cache_formats_disabled_and_zero_rows(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover _read_skew_cache legacy/sentinel formats, cache miss continuation, all-disabled rules, and zero-row skew fallback."""
    from unittest.mock import patch

    from fused_engine.api.routers.blocking import skew_cache_key
    from fused_engine.blocking import blocking_cache_prefix
    from fused_engine.schemas import BlockingRule
    from fused_engine.storage.models import BlockingCache

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, fn VARCHAR, sn VARCHAR)")
    con.executemany(
        "INSERT INTO src_a VALUES (?, ?, ?)",
        [(i, "A" if i <= 4 else f"F{i}", "X" if i % 2 == 0 else f"S{i}") for i in range(1, 13)],
    )
    con.execute(
        "CREATE TABLE src_b (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_b VALUES (100, 'A', 'X'), (101, 'B', 'Y')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}, {"name": "b"}], "link_mode": "link_only"}
    )

    # Seed custom sentinel dict, legacy list (overflow >1.0 and 4-decimal 2-item list), dict-without-skew, empty list, and non-dict/list
    # Patch count_comparisons_with_records so r_uncached has NO BlockingCache row (row is None) BEFORE r_sent
    pfx = blocking_cache_prefix(["src_a", "src_b"], "link_only", 1.0, 42, 14, con=con, store=temp_project_store)
    h_fn = skew_cache_key(BlockingRule(id="r_fn_list", rule_sql="l.fn = r.fn"), pfx)
    h_sn = skew_cache_key(BlockingRule(id="r_sn_empty", rule_sql="l.sn = r.sn"), pfx)
    h_unk = skew_cache_key(BlockingRule(id="r_unk_lb", rule_sql="l.fn = r.fn AND l.sn = r.sn"), pfx)
    h_dict_no_sk = skew_cache_key(BlockingRule(id="r_dict_nosk", rule_sql="l.fn = r.sn AND l.sn = r.fn"), pfx)
    h_sent = skew_cache_key(BlockingRule(id="r_sent", rule_sql="l.sn = r.fn"), pfx)
    with temp_project_store.get_sqlite_session() as sess:
        sess.merge(
            BlockingCache(
                rule_hash=h_fn,
                input_fingerprint="fp1",
                est_pairs=1,
                largest_block_json=[{"block_key": "A", "block_size": 99}],
            )
        )
        sess.merge(BlockingCache(rule_hash=h_sn, input_fingerprint="fp2", est_pairs=0, largest_block_json=[]))
        sess.merge(BlockingCache(rule_hash=h_unk, input_fingerprint="fp3", est_pairs=0, largest_block_json="ignored"))
        sess.merge(
            BlockingCache(rule_hash=h_dict_no_sk, input_fingerprint="fp5", est_pairs=0, largest_block_json={"other": 1})
        )
        sess.merge(
            BlockingCache(
                rule_hash=h_sent, input_fingerprint="fp4", est_pairs=0, largest_block_json={"skew_estimate": 0.4321}
            )
        )
        sess.commit()
    with (
        patch("fused_engine.api.routers.blocking.count_comparisons_with_records", return_value=([], [], {}, 1.0)),
        patch("fused_engine.api.routers.blocking.compute_total_possible_pairs", return_value=10),
    ):
        r_list = await client.post(
            "/api/v1/blocking/analyse",
            json={
                "rules": [
                    {"id": "r_uncached", "rule_sql": "l.fn = r.fn AND l.fn = r.sn"},
                    {"id": "r_fn_list", "rule_sql": "l.fn = r.fn"},
                    {"id": "r_sn_empty", "rule_sql": "l.sn = r.sn"},
                    {"id": "r_unk_lb", "rule_sql": "l.fn = r.fn AND l.sn = r.sn"},
                    {"id": "r_dict_nosk", "rule_sql": "l.fn = r.sn AND l.sn = r.fn"},
                    {"id": "r_sent", "rule_sql": "l.sn = r.fn"},
                ]
            },
        )
    assert r_list.status_code == 200
    assert r_list.json()["cumulative_pair_count"] == 0
    assert r_list.json()["results"][0]["pair_count"] == 0
    assert r_list.json()["results"][1]["skew_estimate"] == 1.0
    assert r_list.json()["results"][2]["skew_estimate"] == 0.0
    assert r_list.json()["results"][5]["skew_estimate"] == pytest.approx(0.4321)

    # Legacy 2-element list with 4-decimal rounding (1 / 14 = 0.0714, vs lb[-1] == 2/14)
    with temp_project_store.get_sqlite_session() as sess:
        sess.merge(
            BlockingCache(
                rule_hash=h_fn,
                input_fingerprint="fp1",
                est_pairs=1,
                largest_block_json=[{"block_key": "A", "block_size": 1}, {"block_key": "B", "block_size": 2}],
            )
        )
        sess.commit()
    r_frac = await client.post(
        "/api/v1/blocking/analyse", json={"rules": [{"id": "r_fn_list", "rule_sql": "l.fn = r.fn"}]}
    )
    assert r_frac.status_code == 200
    assert r_frac.json()["results"][0]["skew_estimate"] == pytest.approx(0.0714)

    # Rule 1 fails in detect_block_skew while rule 2 succeeds (`continue` vs `break`) + block_size > denom clamped to 1.0
    from fused_engine.blocking import BlockSkewResult

    def _skew_first_err_second_huge(*, rule: BlockingRule, **_kw: object) -> list[BlockSkewResult]:
        if rule.id == "r_fail":
            raise RuntimeError("skew boom")
        return [BlockSkewResult(block_key="A", block_size=99)]

    with patch("fused_engine.api.routers.blocking.detect_block_skew", side_effect=_skew_first_err_second_huge):
        r_sk_err = await client.post(
            "/api/v1/blocking/analyse",
            json={
                "rules": [
                    {"id": "r_fail", "rule_sql": "l.fn = r.sn"},
                    {"id": "r_huge", "rule_sql": "l.sn = r.sn AND l.fn = r.sn"},
                ]
            },
        )
    assert r_sk_err.status_code == 200
    assert r_sk_err.json()["results"][0]["skew_estimate"] == 0.0
    assert r_sk_err.json()["results"][1]["skew_estimate"] == 1.0


@pytest.mark.asyncio
async def test_blocking_analyse_null_and_zero_row_tables(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Cover empty detect_block_skew result (`if blocks else 0.0`) and 0-row `max(1, tot_raw)` guard."""
    from unittest.mock import patch

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, fn VARCHAR); INSERT INTO src_a VALUES (1, NULL), (2, NULL)")
    con.execute("CREATE TABLE src_b (unique_id INT, fn VARCHAR); INSERT INTO src_b VALUES (10, NULL)")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}, {"name": "b"}], "link_mode": "link_only"}
    )
    r_null_blocks = await client.post(
        "/api/v1/blocking/analyse", json={"rules": [{"id": "r_null", "rule_sql": "l.fn = r.fn"}]}
    )
    assert r_null_blocks.status_code == 200
    assert r_null_blocks.json()["results"][0]["skew_estimate"] == 0.0

    # Fresh empty tables (0 rows -> tot_raw=0) with mocked BlockSkewResult kill LtE_Eq/LtE_Is on 157 & max(1, tot_raw)
    from fused_engine.blocking import BlockSkewResult

    con.execute(
        "CREATE TABLE src_empty_a (unique_id INT, fn VARCHAR); CREATE TABLE src_empty_b (unique_id INT, fn VARCHAR)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "empty_a"}, {"name": "empty_b"}],
            "link_mode": "link_only",
        }
    )
    with (
        patch("fused_engine.api.routers.blocking.count_comparisons_with_records", return_value=([], [], {}, 1.0)),
        patch("fused_engine.api.routers.blocking.compute_total_possible_pairs", return_value=0),
        patch(
            "fused_engine.api.routers.blocking.detect_block_skew",
            return_value=[BlockSkewResult(block_key="A", block_size=1)],
        ),
    ):
        r_zero_rows = await client.post(
            "/api/v1/blocking/analyse", json={"rules": [{"id": "r_zero", "rule_sql": "l.fn = r.fn"}]}
        )
    assert r_zero_rows.status_code == 200
    assert r_zero_rows.json()["cumulative_pair_count"] == 0
    assert r_zero_rows.json()["results"][0]["skew_estimate"] == 1.0

    # Seed legacy BlockingCache on 0-row tables to kill max(1, tot_raw) -> max(0/2, tot_raw) at line 246
    from fused_engine.api.routers.blocking import skew_cache_key
    from fused_engine.blocking import blocking_cache_prefix
    from fused_engine.schemas import BlockingRule
    from fused_engine.storage.models import BlockingCache

    pfx0 = blocking_cache_prefix(
        ["src_empty_a", "src_empty_b"], "link_only", 1.0, 42, 0, con=con, store=temp_project_store
    )
    h0 = skew_cache_key(BlockingRule(id="r_zcache", rule_sql="l.fn = r.fn"), pfx0)
    with temp_project_store.get_sqlite_session() as sess:
        sess.merge(
            BlockingCache(
                rule_hash=h0,
                input_fingerprint="fp0",
                est_pairs=0,
                largest_block_json=[{"block_key": "A", "block_size": 1}],
            )
        )
        sess.commit()
    with (
        patch("fused_engine.api.routers.blocking.count_comparisons_with_records", return_value=([], [], {}, 1.0)),
        patch("fused_engine.api.routers.blocking.compute_total_possible_pairs", return_value=0),
    ):
        r_zero_cached = await client.post(
            "/api/v1/blocking/analyse", json={"rules": [{"id": "r_zcache", "rule_sql": "l.fn = r.fn"}]}
        )
    assert r_zero_cached.status_code == 200
    assert r_zero_cached.json()["results"][0]["skew_estimate"] == 1.0


@pytest.mark.asyncio
async def test_blocking_analyse_skew_sampling_large_row_cap_and_errors(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover /blocking/analyse _prepare_skew_tables sampling and _SKEW_SAMPLE_LIMIT=500_000 boundary."""
    from unittest.mock import patch

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, fn VARCHAR, sn VARCHAR)")
    con.executemany("INSERT INTO src_a VALUES (?, ?, ?)", [(i, "A" if i <= 9 else f"F{i}", "X") for i in range(1, 13)])
    con.execute(
        "CREATE TABLE src_b (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_b VALUES (100, 'A', 'X'), (101, 'A', 'Y')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}, {"name": "b"}], "link_mode": "link_only"}
    )

    from fused_engine.sqlutil import drop_rel as real_drop_rel

    with (
        patch("fused_engine.api.routers.blocking._SKEW_SAMPLE_LIMIT", 5),
        patch("fused_engine.api.routers.blocking.drop_rel", side_effect=real_drop_rel) as spy_drop_skew,
    ):
        r_smp_link = await client.post(
            "/api/v1/blocking/analyse", json={"rules": [{"id": "r_smp1", "rule_sql": "l.fn = r.fn"}]}
        )
        assert r_smp_link.status_code == 200
        # src_a (12->5 rows) + src_b (2->1 row) => denom=6; verify non-zero skew and explicit drop_rel cleanup
        assert 0.0 < r_smp_link.json()["results"][0]["skew_estimate"] <= 1.0
        assert any(str(c.args[1]).startswith("_fuse_skew_") for c in spy_drop_skew.call_args_list)

        temp_project_store.write_config({**temp_project_store.read_config(), "link_mode": "dedupe_only"})
        with patch("fused_engine.api.routers.blocking.resolve_input_tables", return_value={"a": "src_a", "b": "src_b"}):
            r_smp_ded = await client.post(
                "/api/v1/blocking/analyse", json={"rules": [{"id": "r_smp2", "rule_sql": "l.fn = r.fn"}]}
            )
        assert r_smp_ded.status_code == 200
        # In dedupe_only, total_rows=12 (src_a only), ns=5, sample_rows=5 -> skew is rounded by denom=5
        sk_ded = r_smp_ded.json()["results"][0]["skew_estimate"]
        assert sk_ded in {round(k / 5, 4) for k in range(2, 6)}

    # Test exact _SKEW_SAMPLE_LIMIT=500_000 boundary (500_000 unsampled vs 500_001 sampled) and ns == t_rows boundary
    seen_skew_tables: list[dict[str, str]] = []

    def _spy_skew(
        *, con: object, input_tables: dict[str, str], rule: object, limit: int, link_type: str
    ) -> list[object]:
        del con, rule, limit, link_type
        seen_skew_tables.append(dict(input_tables))
        return []

    with (
        patch("fused_engine.api.routers.blocking.detect_block_skew", side_effect=_spy_skew),
        patch("fused_engine.api.routers.blocking.count_comparisons_with_records", return_value=([], [], {}, 1.0)),
        patch("fused_engine.api.routers.blocking.compute_total_possible_pairs", return_value=10),
    ):
        temp_project_store.write_config({**temp_project_store.read_config(), "link_mode": "dedupe_only"})
        with patch("fused_engine.api.routers.blocking.count_table_rows", return_value=500_000):
            await client.post("/api/v1/blocking/analyse", json={"rules": [{"id": "r_b1", "rule_sql": "l.fn = r.fn"}]})
        assert seen_skew_tables[-1]["a"] == "src_a"

        with patch("fused_engine.api.routers.blocking.count_table_rows", return_value=500_001):
            await client.post("/api/v1/blocking/analyse", json={"rules": [{"id": "r_b2", "rule_sql": "l.fn = r.fn"}]})
        assert seen_skew_tables[-1]["a"].startswith("_fuse_skew_")


@pytest.mark.asyncio
async def test_blocking_analyse_skew_sample_precision_and_dedupe_targets(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover _prepare_skew_tables rounding precision, t_rows == ns no-sample boundary, and dedupe_only target scoping."""
    from typing import Any
    from unittest.mock import patch

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a AS SELECT i AS unique_id, 'A' AS fn, 'X' AS sn FROM range(1, 12) t(i)")
    con.execute("CREATE TABLE src_b AS SELECT i + 100 AS unique_id, 'A' AS fn, 'X' AS sn FROM range(1, 3) t(i)")
    seen_skew_counts: list[dict[str, tuple[str, int]]] = []

    def _spy_skew_counts(*, con: Any, input_tables: dict[str, str], **_kw: object) -> list[object]:
        seen_skew_counts.append(
            {k: (t, int(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])) for k, t in input_tables.items()}
        )
        return []

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}, {"name": "b"}], "link_mode": "link_only"}
    )
    with (
        patch("fused_engine.api.routers.blocking._SKEW_SAMPLE_LIMIT", 7),
        patch("fused_engine.api.routers.blocking.detect_block_skew", side_effect=_spy_skew_counts),
    ):
        await client.post("/api/v1/blocking/analyse", json={"rules": [{"id": "r_ns1", "rule_sql": "l.fn = r.fn"}]})
        assert seen_skew_counts[-1]["a"][1] == 6
        assert seen_skew_counts[-1]["b"][1] == 1

    # limit=3 on 20 + 2 rows -> 3*2/22=0.27 -> round=0, max(1,0)=1 kills max(0/2, ...); 2+1 with limit=2 kills t_rows > ns vs >=
    con.execute("CREATE TABLE src_m_a AS SELECT i AS unique_id, 'A' AS fn FROM range(1, 21) t(i)")
    con.execute("CREATE TABLE src_m_b AS SELECT i + 100 AS unique_id, 'A' AS fn FROM range(1, 3) t(i)")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "m_a"}, {"name": "m_b"}], "link_mode": "link_only"}
    )
    with (
        patch("fused_engine.api.routers.blocking._SKEW_SAMPLE_LIMIT", 3),
        patch("fused_engine.api.routers.blocking.detect_block_skew", side_effect=_spy_skew_counts),
    ):
        await client.post("/api/v1/blocking/analyse", json={"rules": [{"id": "r_min1", "rule_sql": "l.fn = r.fn"}]})
        assert seen_skew_counts[-1]["m_b"][1] == 1

    # When total_rows=3 > limit=2, t_rows=1 == ns=round(2*1/3)=1 so eq_b must NOT be sampled (kills > vs >=)
    con.execute("CREATE TABLE src_eq_a AS SELECT i AS unique_id, 'A' AS fn, 'X' AS sn FROM range(1, 3) t(i)")
    con.execute("CREATE TABLE src_eq_b AS SELECT i + 100 AS unique_id, 'A' AS fn, 'X' AS sn FROM range(1, 2) t(i)")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "eq_a"}, {"name": "eq_b"}], "link_mode": "link_only"}
    )
    with (
        patch("fused_engine.api.routers.blocking._SKEW_SAMPLE_LIMIT", 2),
        patch("fused_engine.api.routers.blocking.detect_block_skew", side_effect=_spy_skew_counts),
    ):
        await client.post("/api/v1/blocking/analyse", json={"rules": [{"id": "r_ns_eq", "rule_sql": "l.fn = r.fn"}]})
        assert seen_skew_counts[-1]["eq_a"][0].startswith("_fuse_skew_")
        assert seen_skew_counts[-1]["eq_b"] == ("src_eq_b", 1)

    # dedupe_only with 3 tables: continue vs break on non-target ded_b must keep ded_c in skew_tables
    con.execute("CREATE TABLE src_ded_a AS SELECT i AS unique_id, 'A' AS fn, 'X' AS sn FROM range(1, 9) t(i)")
    con.execute("CREATE TABLE src_ded_b AS SELECT i + 100 AS unique_id, 'A' AS fn, 'X' AS sn FROM range(1, 9) t(i)")
    con.execute("CREATE TABLE src_ded_c AS SELECT i + 200 AS unique_id, 'A' AS fn, 'X' AS sn FROM range(1, 9) t(i)")
    temp_project_store.write_config({**temp_project_store.read_config(), "link_mode": "dedupe_only"})
    with (
        patch("fused_engine.api.routers.blocking._SKEW_SAMPLE_LIMIT", 9),
        patch(
            "fused_engine.api.routers.blocking.resolve_input_tables",
            return_value={"ded_a": "src_ded_a", "ded_b": "src_ded_b", "ded_c": "src_ded_c"},
        ),
        patch("fused_engine.api.routers.blocking.detect_block_skew", side_effect=_spy_skew_counts),
    ):
        await client.post("/api/v1/blocking/analyse", json={"rules": [{"id": "r_ded_tgt", "rule_sql": "l.fn = r.fn"}]})
        assert set(seen_skew_counts[-1]) == {"ded_a", "ded_b", "ded_c"}
        assert seen_skew_counts[-1]["ded_a"] == ("src_ded_a", 8)

    with (
        patch("fused_engine.api.routers.blocking._SKEW_SAMPLE_LIMIT", 4),
        patch(
            "fused_engine.api.routers.blocking.resolve_input_tables",
            return_value={"ded_a": "src_ded_a", "ded_b": "src_ded_b", "ded_c": "src_ded_c"},
        ),
        patch("fused_engine.api.routers.blocking.detect_block_skew", side_effect=_spy_skew_counts),
    ):
        await client.post("/api/v1/blocking/analyse", json={"rules": [{"id": "r_ded_cont", "rule_sql": "l.sn = r.sn"}]})
        assert set(seen_skew_counts[-1]) == {"ded_a", "ded_b", "ded_c"}
        assert seen_skew_counts[-1]["ded_a"][0].startswith("_fuse_skew_")
        assert seen_skew_counts[-1]["ded_a"][1] == 4
        assert seen_skew_counts[-1]["ded_b"] == ("src_ded_b", 8)


@pytest.mark.asyncio
async def test_blocking_analyse_sample_proportion_and_cap(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover _analysis_sample_prop boundaries (100k, 100k+1, 1M, 1M+1) and total_possible_pairs cap."""
    from unittest.mock import patch

    from fused_engine.blocking import ComparisonCountResult

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, fn VARCHAR); INSERT INTO src_a VALUES (1, 'A')")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}], "link_mode": "dedupe_only"}
    )

    # _analysis_sample_prop boundaries (100_000->1.0, 100_001->0.20, 1_000_000->0.20, 1_000_001->0.05) + cap vs no-cap
    fake_cnt = [
        ComparisonCountResult(rule_id="r_cap", rule_sql="l.fn = r.fn", pair_count=999, cumulative_pair_count=999)
    ]
    for fake_rows, exp_prop, eff_prop, exp_out in (
        (100_000, 1.0, 1.0, 999),
        (100_001, 0.20, 0.2, 50),
        (1_000_000, 0.20, 0.2, 50),
        (1_000_001, 0.05, 0.05, 50),
    ):
        with (
            patch("fused_engine.api.routers.blocking.count_table_rows", return_value=fake_rows),
            patch(
                "fused_engine.api.routers.blocking.count_comparisons_with_records",
                return_value=(fake_cnt, [], {}, eff_prop),
            ) as mock_cnt,
            patch("fused_engine.api.routers.blocking.compute_total_possible_pairs", return_value=50),
            patch("fused_engine.api.routers.blocking._compute_rule_skews", return_value={}),
        ):
            r_cap = await client.post(
                "/api/v1/blocking/analyse", json={"rules": [{"id": "r_cap", "rule_sql": "l.fn = r.fn"}]}
            )
            assert r_cap.status_code == 200
            assert mock_cnt.call_args.kwargs["record_sample_proportion"] == pytest.approx(exp_prop)
            assert r_cap.json()["cumulative_pair_count"] == exp_out
            assert r_cap.json()["results"][0]["pair_count"] == exp_out
            assert r_cap.json()["results"][0]["skew_estimate"] == 0.0


@pytest.mark.asyncio
async def test_blocking_analyse_or_union_exact_boundary_and_mismatch_ids(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover _compute_or_union_counts len(cnt_res)==len(branches), mismatching rule_id fallback, and first_enabled=False."""
    from unittest.mock import patch

    from fused_engine.blocking import ComparisonCountResult

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_a VALUES (1, 'A', 'X')")
    con.execute("CREATE TABLE src_b (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_b VALUES (2, 'A', 'X')")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}, {"name": "b"}], "link_mode": "link_only"}
    )
    # Exact len(cnt_res) == len(branches) == 2 skips count_or_rule_union
    with (
        patch(
            "fused_engine.api.routers.blocking.count_comparisons_with_records",
            return_value=(
                [
                    ComparisonCountResult(rule_id="r_eq_1", rule_sql="s1", pair_count=1, cumulative_pair_count=1),
                    ComparisonCountResult(rule_id="r_eq_2", rule_sql="s2", pair_count=2, cumulative_pair_count=3),
                ],
                [],
                {},
                1.0,
            ),
        ),
        patch("fused_engine.api.routers.blocking.count_or_rule_union", return_value=99) as mock_eq,
        patch("fused_engine.api.routers.blocking._compute_rule_skews", return_value={}),
    ):
        r_eq = await client.post(
            "/api/v1/blocking/analyse", json={"rules": [{"id": "r_eq", "rule_sql": "l.fn = r.fn OR l.sn = r.sn"}]}
        )
        assert r_eq.status_code == 200
        assert mock_eq.call_count == 0
        assert r_eq.json()["results"][0]["pair_count"] == 3

    # Mismatching rule_ids ('aaa_1' <= 'r_mis_1' and 'zzz_1' >= 'r_mis_1') kill both Eq_LtE#0 and Eq_GtE#0
    for bad_prefix in ("aaa", "zzz"):
        with (
            patch(
                "fused_engine.api.routers.blocking.count_comparisons_with_records",
                return_value=(
                    [
                        ComparisonCountResult(
                            rule_id=f"{bad_prefix}_1", rule_sql="s1", pair_count=1, cumulative_pair_count=1
                        ),
                        ComparisonCountResult(
                            rule_id=f"{bad_prefix}_2", rule_sql="s2", pair_count=2, cumulative_pair_count=3
                        ),
                    ],
                    [],
                    {},
                    1.0,
                ),
            ),
            patch("fused_engine.api.routers.blocking.count_or_rule_union", return_value=9) as mock_mis,
            patch("fused_engine.api.routers.blocking._compute_rule_skews", return_value={}),
        ):
            r_mis = await client.post(
                "/api/v1/blocking/analyse", json={"rules": [{"id": "r_mis", "rule_sql": "l.fn = r.fn OR l.sn = r.sn"}]}
            )
            assert r_mis.status_code == 200
            assert mock_mis.call_count == 1
            assert r_mis.json()["results"][0]["pair_count"] == 9

    # First enabled is 1-branch, second is 2-branch OR whose branch IDs happen to match cnt_res[:2]: first_enabled=False must still call count_or_rule_union
    with (
        patch(
            "fused_engine.api.routers.blocking.count_comparisons_with_records",
            return_value=(
                [
                    ComparisonCountResult(rule_id="r_or2_1", rule_sql="s1", pair_count=1, cumulative_pair_count=1),
                    ComparisonCountResult(rule_id="r_or2_2", rule_sql="s2", pair_count=2, cumulative_pair_count=3),
                ],
                [],
                {},
                1.0,
            ),
        ),
        patch("fused_engine.api.routers.blocking.count_or_rule_union", return_value=7) as mock_fe,
        patch("fused_engine.api.routers.blocking._compute_rule_skews", return_value={}),
    ):
        r_fe = await client.post(
            "/api/v1/blocking/analyse",
            json={
                "rules": [
                    {"id": "r_one", "rule_sql": "l.fn = r.fn"},
                    {"id": "r_or2", "rule_sql": "l.fn = r.fn OR l.sn = r.sn"},
                ]
            },
        )
        assert r_fe.status_code == 200
        assert mock_fe.call_count == 1
        assert r_fe.json()["results"][1]["pair_count"] == 7


@pytest.mark.asyncio
async def test_blocking_analyse_or_union_fast_path_and_error_guards(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover _compute_or_union_counts fast-path vs fallback, counts_by_sql fallback, and 422/HTTPException propagation."""
    from unittest.mock import patch

    from fastapi import HTTPException

    from fused_engine.blocking import ComparisonCountResult

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_a VALUES (1, 'A', 'X')")
    con.execute("CREATE TABLE src_b (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_b VALUES (2, 'A', 'X')")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}, {"name": "b"}], "link_mode": "link_only"}
    )
    three_or_cnt = [
        ComparisonCountResult(rule_id="r_or3_1", rule_sql="s1", pair_count=2, cumulative_pair_count=2),
        ComparisonCountResult(rule_id="r_or3_2", rule_sql="s2", pair_count=3, cumulative_pair_count=4),
        ComparisonCountResult(rule_id="r_or3_3", rule_sql="s3", pair_count=5, cumulative_pair_count=7),
        ComparisonCountResult(rule_id="r_or_next_1", rule_sql="s4", pair_count=1, cumulative_pair_count=8),
        ComparisonCountResult(rule_id="r_or_next_2", rule_sql="s5", pair_count=1, cumulative_pair_count=9),
    ]
    with (
        patch(
            "fused_engine.api.routers.blocking.count_comparisons_with_records", return_value=(three_or_cnt, [], {}, 1.0)
        ),
        patch("fused_engine.api.routers.blocking.count_or_rule_union", return_value=11) as mock_union,
        patch("fused_engine.api.routers.blocking._compute_rule_skews", return_value={}),
    ):
        r_or3 = await client.post(
            "/api/v1/blocking/analyse",
            json={
                "rules": [
                    {"id": "r_dis", "rule_sql": "l.fn = r.fn", "enabled": False},
                    {"id": "r_or3", "rule_sql": "l.fn = r.fn OR l.sn = r.sn OR l.fn = r.sn"},
                    {"id": "r_or_next", "rule_sql": "l.fn = r.fn OR l.sn = r.sn"},
                ]
            },
        )
        assert r_or3.status_code == 200
        assert mock_union.call_count == 1
        assert [x["pair_count"] for x in r_or3.json()["results"]] == [0, 7, 11]
        assert r_or3.json()["cumulative_pair_count"] == 9

    # Test when first enabled rule is 1-branch, second OR rule cannot reuse fast-path and calls count_or_rule_union
    with (
        patch(
            "fused_engine.api.routers.blocking.count_comparisons_with_records",
            return_value=(
                [
                    ComparisonCountResult(
                        rule_id="other_id", rule_sql="l.fn = r.fn", pair_count=4, cumulative_pair_count=4
                    ),
                    ComparisonCountResult(rule_id="r_or2_1", rule_sql="x1", pair_count=2, cumulative_pair_count=5),
                    ComparisonCountResult(rule_id="r_or2_2", rule_sql="x2", pair_count=3, cumulative_pair_count=8),
                ],
                [],
                {},
                1.0,
            ),
        ),
        patch("fused_engine.api.routers.blocking.count_or_rule_union", return_value=6) as mock_union2,
        patch("fused_engine.api.routers.blocking._compute_rule_skews", return_value={}),
    ):
        r_sql_fb = await client.post(
            "/api/v1/blocking/analyse",
            json={
                "rules": [
                    {"id": "r_sql_match", "rule_sql": "l.fn = r.fn"},
                    {"id": "r_or2", "rule_sql": "l.fn = r.fn OR l.sn = r.sn"},
                ]
            },
        )
        assert r_sql_fb.status_code == 200
        assert mock_union2.call_count == 1
        assert [x["pair_count"] for x in r_sql_fb.json()["results"]] == [4, 6]

    with patch(
        "fused_engine.api.routers.blocking.count_comparisons_with_records", side_effect=RuntimeError("ana-boom")
    ):
        assert (
            await client.post("/api/v1/blocking/analyse", json={"rules": [{"id": "r1", "rule_sql": "l.fn = r.fn"}]})
        ).status_code == 422
    with patch(
        "fused_engine.api.routers.blocking.count_comparisons_with_records",
        side_effect=HTTPException(status_code=409, detail="conflict"),
    ):
        assert (
            await client.post("/api/v1/blocking/analyse", json={"rules": [{"id": "r1", "rule_sql": "l.fn = r.fn"}]})
        ).status_code == 409


@pytest.mark.asyncio
async def test_metablocking_preview_no_columns_and_unexpected_error(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover metablocking preview empty-column early return (line 207) and 422 error handler (lines 471-472)."""
    from unittest.mock import patch

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_uid_only (unique_id INT); INSERT INTO src_uid_only VALUES (1), (2)")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "uid_only"}],
            "link_mode": "dedupe_only",
            "blocking": [],
        }
    )
    r_none = await client.post("/api/v1/blocking/metablocking/preview", json={"enabled": True})
    assert r_none.status_code == 200
    assert (r_none.json()["raw_pairs"], r_none.json()["kept_pairs"], r_none.json()["edge_reduction_pct"]) == (0, 0, 0.0)

    with patch("fused_engine.api.routers.blocking._compute_mb_preview", side_effect=RuntimeError("mb-boom")):
        r_err = await client.post("/api/v1/blocking/metablocking/preview", json={"enabled": True})
        assert r_err.status_code == 422
        assert "Meta-blocking preview failed" in r_err.json()["detail"]
