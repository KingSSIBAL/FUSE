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
    del temp_project_store
    r_get = await client.get("/api/v1/blocking/rules")
    assert r_get.status_code == 200

    rules_payload = [{"id": "r1", "rule_sql": "l.first_name = r.first_name and l.surname = r.surname"}]
    assert (await client.post("/api/v1/blocking/rules", json=rules_payload)).status_code == 405
    r_put = await client.put("/api/v1/blocking/rules", json=rules_payload)
    assert r_put.status_code == 200

    r_val = await client.post("/api/v1/blocking/validate", json={"rule_sql": "l.first_name = r.first_name"})
    assert r_val.status_code == 200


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

    temp_project_store.mark_stage_done("predict")
    r_clear = await client.put("/api/v1/blocking/rules", json=[])
    assert r_clear.status_code == 200
    assert r_clear.json() == []
    assert temp_project_store.get_stage_state()["predict"]["status"] == "stale"


@pytest.mark.asyncio
async def test_blocking_suggestions_single_multi_sampled_and_error_guards(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover GET /blocking/suggestions across empty, 1-col, multi-source, >1M sampled estimation, and error paths."""
    from unittest.mock import patch

    from fastapi import HTTPException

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
    assert [s["rule_sql"] for s in r_1col.json()] == ['l."fn" = r."fn"']
    assert r_1col.json()[0]["estimated_pairs"] == 1

    con.execute(
        "CREATE TABLE src_s2 (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_s2 VALUES (10, 'A', 'X'), (11, 'B', 'Y')"
    )
    con.execute(
        "DROP TABLE src_s1; CREATE TABLE src_s1 (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_s1 VALUES (1, 'A', 'X'), (2, 'A', 'Y')"
    )
    for mode, exp_est in (("link_only", 2), ("link_and_dedupe", 3)):
        temp_project_store.write_config(
            {**temp_project_store.read_config(), "sources": [{"name": "s1"}, {"name": "s2"}], "link_mode": mode}
        )
        r_ms = await client.get("/api/v1/blocking/suggestions")
        assert r_ms.status_code == 200
        assert len(r_ms.json()) == 3
        assert r_ms.json()[1]["estimated_pairs"] == exp_est

    with patch("fused_engine.api.routers.blocking.count_table_rows", return_value=1_500_000):
        for mode in ("dedupe_only", "link_only", "link_and_dedupe"):
            temp_project_store.write_config(
                {**temp_project_store.read_config(), "sources": [{"name": "s1"}, {"name": "s2"}], "link_mode": mode}
            )
            r_smp = await client.get("/api/v1/blocking/suggestions")
            assert r_smp.status_code == 200
            assert len(r_smp.json()) >= 1

    with patch("fused_engine.api.routers.blocking.resolve_input_tables", side_effect=RuntimeError("sug-boom")):
        r_err = await client.get("/api/v1/blocking/suggestions")
        assert r_err.status_code == 422
        assert r_err.json()["code"] == "BLOCKING_SUGGESTIONS_FAILED"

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

    from fused_engine.api.routers.blocking import skew_cache_key
    from fused_engine.blocking import blocking_cache_prefix
    from fused_engine.schemas import BlockingRule
    from fused_engine.storage.models import BlockingCache

    r_empty = await client.post("/api/v1/blocking/analyse", json={"rules": []})
    assert r_empty.status_code == 200
    assert (r_empty.json()["results"], r_empty.json()["cumulative_pair_count"]) == ([], 0)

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
    assert res1[0]["pair_count"] == 0
    assert res1[0]["skew_estimate"] == 0.0
    assert res1[1]["pair_count"] == res1[3]["pair_count"] > 0

    # Second call hits cached skew dict and `if not misses: return cached_skew`
    r_mix2 = await client.post("/api/v1/blocking/analyse", json={"rules": rules_mix})
    assert r_mix2.status_code == 200
    assert r_mix2.json()["results"] == res1

    # Seed legacy list-format largest_block_json (non-empty and empty) + unexpected non-dict/list + skew failure fallback
    pfx = blocking_cache_prefix(["src_a", "src_b"], "link_only", 1.0, 42, 14, con=con, store=temp_project_store)
    h_fn = skew_cache_key(BlockingRule(id="r_fn_list", rule_sql="l.fn = r.fn"), pfx)
    h_sn = skew_cache_key(BlockingRule(id="r_sn_empty", rule_sql="l.sn = r.sn"), pfx)
    h_unk = skew_cache_key(BlockingRule(id="r_unk_lb", rule_sql="l.fn = r.fn AND l.sn = r.sn"), pfx)
    with temp_project_store.get_sqlite_session() as sess:
        sess.merge(
            BlockingCache(
                rule_hash=h_fn,
                input_fingerprint="fp1",
                est_pairs=1,
                largest_block_json=[{"block_key": "A", "block_size": 7}],
            )
        )
        sess.merge(BlockingCache(rule_hash=h_sn, input_fingerprint="fp2", est_pairs=0, largest_block_json=[]))
        sess.merge(BlockingCache(rule_hash=h_unk, input_fingerprint="fp3", est_pairs=0, largest_block_json="ignored"))
        sess.commit()
    r_list = await client.post(
        "/api/v1/blocking/analyse",
        json={
            "rules": [
                {"id": "r_fn_list", "rule_sql": "l.fn = r.fn"},
                {"id": "r_sn_empty", "rule_sql": "l.sn = r.sn"},
                {"id": "r_unk_lb", "rule_sql": "l.fn = r.fn AND l.sn = r.sn"},
            ]
        },
    )
    assert r_list.status_code == 200
    assert r_list.json()["results"][0]["skew_estimate"] == pytest.approx(0.5)
    assert r_list.json()["results"][1]["skew_estimate"] == 0.0

    with patch("fused_engine.api.routers.blocking.detect_block_skew", side_effect=RuntimeError("skew boom")):
        r_sk_err = await client.post(
            "/api/v1/blocking/analyse", json={"rules": [{"id": "r_sk_err", "rule_sql": "l.fn = r.sn"}]}
        )
        assert r_sk_err.status_code == 200
        assert r_sk_err.json()["results"][0]["skew_estimate"] == 0.0


@pytest.mark.asyncio
async def test_blocking_analyse_skew_sampling_large_row_cap_and_errors(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover /blocking/analyse _prepare_skew_tables sampling, large-row _analysis_sample_prop cap, and error guards."""
    from unittest.mock import patch

    from fastapi import HTTPException

    from fused_engine.blocking import ComparisonCountResult

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, fn VARCHAR, sn VARCHAR)")
    con.executemany("INSERT INTO src_a VALUES (?, ?, ?)", [(i, "A" if i <= 4 else f"F{i}", "X") for i in range(1, 13)])
    con.execute("CREATE TABLE src_b (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_b VALUES (100, 'A', 'X')")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}, {"name": "b"}], "link_mode": "link_only"}
    )

    with patch("fused_engine.api.routers.blocking._SKEW_SAMPLE_LIMIT", 5):
        r_smp_link = await client.post(
            "/api/v1/blocking/analyse", json={"rules": [{"id": "r_smp1", "rule_sql": "l.fn = r.fn"}]}
        )
        assert r_smp_link.status_code == 200
        temp_project_store.write_config({**temp_project_store.read_config(), "link_mode": "dedupe_only"})
        with patch("fused_engine.api.routers.blocking.resolve_input_tables", return_value={"a": "src_a", "b": "src_b"}):
            r_smp_ded = await client.post(
                "/api/v1/blocking/analyse", json={"rules": [{"id": "r_smp2", "rule_sql": "l.fn = r.fn"}]}
            )
        assert r_smp_ded.status_code == 200

    # Large-row _analysis_sample_prop (0.20 and 0.05) + cap when eff_prop < 1.0 + error propagation
    fake_cnt = [
        ComparisonCountResult(rule_id="r_cap", rule_sql="l.fn = r.fn", pair_count=999, cumulative_pair_count=999)
    ]
    for fake_rows in (200_000, 2_000_000):
        with (
            patch("fused_engine.api.routers.blocking.count_table_rows", return_value=fake_rows),
            patch(
                "fused_engine.api.routers.blocking.count_comparisons_with_records", return_value=(fake_cnt, [], {}, 0.2)
            ),
            patch("fused_engine.api.routers.blocking.compute_total_possible_pairs", return_value=50),
            patch("fused_engine.api.routers.blocking._compute_rule_skews", return_value={}),
        ):
            r_cap = await client.post(
                "/api/v1/blocking/analyse", json={"rules": [{"id": "r_cap", "rule_sql": "l.fn = r.fn"}]}
            )
            assert r_cap.status_code == 200
            assert r_cap.json()["cumulative_pair_count"] == 50
            assert r_cap.json()["results"][0]["pair_count"] == 50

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
    assert (r_none.json()["raw_pairs"], r_none.json()["kept_pairs"]) == (0, 0)

    with patch("fused_engine.api.routers.blocking._compute_mb_preview", side_effect=RuntimeError("mb-boom")):
        r_err = await client.post("/api/v1/blocking/metablocking/preview", json={"enabled": True})
        assert r_err.status_code == 422
        assert "Meta-blocking preview failed" in r_err.json()["detail"]
