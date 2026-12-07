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
