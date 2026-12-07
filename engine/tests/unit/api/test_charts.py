"""Unit tests for Charts router endpoints and specs (/api/v1/charts/*, completeness, accuracy, linker, waterfall)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from fused_engine.api.routers.charts import get_chart_spec, score_pair_chart
from fused_engine.cache import invalidate_cache_sync
from fused_engine.schemas import ScorePairRequest
from fused_engine.sqlutil import sql_str, table_exists
from fused_engine.storage.models import ModelVersion

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore


@pytest.mark.asyncio
async def test_completeness_chart_source_name_resolution(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify completeness chart resolves tbl_name via input_tables and norm_/src_ prefixes."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE norm_customers (unique_id INT, name VARCHAR); INSERT INTO norm_customers VALUES (1, 'Alice')"
    )
    con.execute("CREATE TABLE src_orders (unique_id INT, item VARCHAR); INSERT INTO src_orders VALUES (10, 'Book')")

    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "customers"}]
    temp_project_store.write_config(cfg)

    # 1. Resolves via input_tables mapping
    r1 = await client.get("/api/v1/charts/completeness", params={"source_name": "customers"})
    assert r1.status_code == 200

    # 2. Resolves via src_ prefix
    r2 = await client.get("/api/v1/charts/completeness", params={"source_name": "orders"})
    assert r2.status_code == 200

    # 3. Direct table name
    r3 = await client.get("/api/v1/charts/completeness", params={"source_name": "norm_customers"})
    assert r3.status_code == 200

    # 4. Unknown source raises 404
    r4 = await client.get("/api/v1/charts/completeness", params={"source_name": "nonexistent"})
    assert r4.status_code == 404


@pytest.mark.asyncio
async def test_charts_resolve_model_padding_variants(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify charts resolve padded vs unpadded ModelVersion rows."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_v1 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_v1 VALUES ('1', '2', 4.0), ('3', '4', -2.0)"
    )
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "dedupe_only", "comparisons": [comp]},
                threshold_weight=2.4,
                applied=False,
            )
        )
        s.add(
            ModelVersion(
                version="v0002",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "link_only", "comparisons": [comp]},
                threshold_weight=2.4,
                applied=False,
            )
        )
        s.commit()

    r1 = await client.get("/api/v1/charts/match_weights_histogram", params={"model_version": "v0001"})
    assert r1.status_code == 200
    assert r1.json()["kind"] == "match_weights_histogram"
    assert isinstance(r1.json()["spec"], dict)

    r2 = await client.get("/api/v1/charts/m_u_parameters", params={"model_version": "v2"})
    assert r2.status_code == 200
    assert r2.json()["kind"] == "m_u_parameters"


def test_linker_chart_aligns_link_type_and_target_tables(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify _build_linker_chart computes eff_lt via resolve_link_type, aligns use_all, and passes updated link_type."""

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('1', 'Alice')")
    con.execute("CREATE TABLE src_b (unique_id VARCHAR, name VARCHAR); INSERT INTO src_b VALUES ('2', 'Bob')")

    captured: list[tuple[dict[str, str], str]] = []

    def _fake_linker(*, con: Any, input_tables: dict[str, str], settings: dict[str, Any], **_: Any) -> object:
        captured.append((dict(input_tables), str(settings["link_type"])))
        return object()

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "dedupe_only"},
                applied=True,
            )
        )
        s.commit()

    base_cfg: dict[str, Any] = {"sources": [{"name": "a"}, {"name": "b"}]}
    with (
        patch("fused_engine.api.routers.charts.create_splink_linker", side_effect=_fake_linker),
        patch("fused_engine.api.routers.charts.generate_unlinkables_chart", return_value={"mark": "bar"}),
    ):
        # 1. Two tables with settings_dict link_type='dedupe_only' -> 1 target table & dedupe_only
        temp_project_store.write_config({**base_cfg, "link_mode": "link_only"})
        invalidate_cache_sync("charts")
        get_chart_spec("unlinkables", store=temp_project_store)
        assert len(captured[-1][0]) == 1
        assert captured[-1][1] == "dedupe_only"

        # 2. One table with settings_dict link_type='link_only' -> forced dedupe_only
        with temp_project_store.get_sqlite_session() as s:
            mv = s.query(ModelVersion).filter_by(version="v1").first()
            assert mv is not None
            mv.settings_json = {"link_type": "link_only"}
            s.commit()
        temp_project_store.write_config({"sources": [{"name": "a"}], "link_mode": "dedupe_only"})
        invalidate_cache_sync("charts")
        get_chart_spec("unlinkables", store=temp_project_store)
        assert len(captured[-1][0]) == 1
        assert captured[-1][1] == "dedupe_only"

        # 3. Two tables with settings_dict omitting link_type, cfg link_mode='link_only' -> both tables & link_only
        with temp_project_store.get_sqlite_session() as s:
            mv = s.query(ModelVersion).filter_by(version="v1").first()
            assert mv is not None
            mv.settings_json = {"comparisons": []}
            s.commit()
        temp_project_store.write_config({**base_cfg, "link_mode": "link_only"})
        invalidate_cache_sync("charts")
        get_chart_spec("unlinkables", store=temp_project_store)
        assert len(captured[-1][0]) == 2
        assert captured[-1][1] == "link_only"


def test_linker_chart_distinct_uid_col_unlinkables(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify _build_linker_chart forwards cfg and uid_col so distinct unique_id_col rows in src_r are not NULL-dropped in unlinkables."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_l (left_pk VARCHAR, name VARCHAR); INSERT INTO src_l VALUES ('1', 'Alice'), ('2', 'Alice')"
    )
    con.execute(
        "CREATE TABLE src_r (right_pk VARCHAR, name VARCHAR); INSERT INTO src_r VALUES ('10', NULL), ('11', NULL), ('12', NULL), ('13', NULL)"
    )
    temp_project_store.write_config(
        {
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "l", "unique_id_col": "left_pk"}, {"name": "r", "unique_id_col": "right_pk"}],
        }
    )
    settings_dict: dict[str, Any] = {
        "link_type": "link_and_dedupe",
        "unique_id_column_name": "left_pk",
        "comparisons": [
            {
                "output_column_name": "name",
                "comparison_levels": [
                    {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1},
                    {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                ],
            }
        ],
    }

    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json=settings_dict, applied=True))
        s.commit()

    invalidate_cache_sync("charts")
    spec_val = get_chart_spec("unlinkables", store=temp_project_store).spec
    assert isinstance(spec_val, dict)
    spec: dict[str, Any] = spec_val
    datasets = spec.get("datasets")
    data_dict = spec.get("data")
    data_values = data_dict.get("values", []) if isinstance(data_dict, dict) else []
    rows: list[dict[str, Any]] = (
        next((v for v in datasets.values() if isinstance(v, list)), [])
        if isinstance(datasets, dict)
        else (data_values if isinstance(data_values, list) else [])
    )
    assert rows
    props = [float(r["prop"]) for r in rows if "prop" in r]
    assert any(p == pytest.approx(2 / 6, abs=0.05) for p in props)
    assert all(p < 0.99 for p in props)


def test_find_record_respects_active_sources_and_exact_colon_uid(temp_project_store: ProjectStore) -> None:
    """Verify score_pair_chart resolves active sources and colon UIDs."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_s1 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s1 VALUES ('s2:abc', 'Alice')")
    con.execute(
        "CREATE TABLE src_s2 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s2 VALUES ('abc', 'Bob'), ('only2', 'Carol')"
    )
    temp_project_store.write_config({"link_mode": "dedupe_only", "sources": [{"name": "s1"}]})
    comp = {
        "output_column_name": "name",
        "comparison_levels": [{"sql_condition": '"name_l" = "name_r"'}, {"sql_condition": "ELSE"}],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "dedupe_only", "comparisons": [comp]},
                applied=True,
            )
        )
        s.commit()

    with patch("fused_engine.api.routers.charts.score_pair_waterfall_from_settings", return_value={"mark": "bar"}):
        res = score_pair_chart(
            ScorePairRequest(uid_l="s2:abc", uid_r="s2:abc", src_l="s1", src_r="s1", model_version="v0001"),
            store=temp_project_store,
        )
        assert res.spec == {"mark": "bar"}

    with pytest.raises(HTTPException) as exc1:
        score_pair_chart(
            ScorePairRequest(uid_l="s2:only2", uid_r="s2:abc", src_l="default", src_r="default", model_version="v0001"),
            store=temp_project_store,
        )
    assert exc1.value.status_code == 404


def test_chart_model_strips_fuse_keys_and_waterfall_passes_cfg(temp_project_store: ProjectStore) -> None:
    """Verify _resolve_chart_model strips __fuse_* keys for SettingsCreator and score_pair_chart forwards cfg=cfg."""
    from fused_engine.schemas import ScorePairRequest

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('1', 'Alice'), ('2', 'Alice')"
    )
    temp_project_store.write_config(
        {"link_mode": "dedupe_only", "sources": [{"name": "a", "unique_id_col": "unique_id"}]}
    )
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={
                    "link_type": "dedupe_only",
                    "comparisons": [comp],
                    "__fuse_splink_version": "5.0.0",
                    "__fuse_internal": 1,
                },
                applied=True,
            )
        )
        s.commit()

        resp = get_chart_spec("m_u_parameters", model_version="v0001", store=temp_project_store)
    assert resp.kind == "m_u_parameters"
    assert isinstance(resp.spec, dict)

    with patch(
        "fused_engine.api.routers.charts.score_pair_waterfall_from_settings", return_value={"mark": "bar"}
    ) as mock_wf:
        wf = score_pair_chart(
            ScorePairRequest(uid_l="1", uid_r="2", src_l="a", src_r="a", model_version="v0001"),
            store=temp_project_store,
        )
        assert wf.spec == {"mark": "bar"}
        assert mock_wf.call_args.kwargs["cfg"]["sources"][0]["name"] == "a"


def test_find_record_explicit_source_does_not_fallback(temp_project_store: ProjectStore) -> None:
    """Verify explicit preferred_src never falls back to other sources even if unique_id exists elsewhere."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_s1 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s1 VALUES ('10', 'Alice')")
    con.execute("CREATE TABLE src_s2 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s2 VALUES ('10', 'Bob')")
    temp_project_store.write_config({"link_mode": "link_only", "sources": [{"name": "s1"}, {"name": "s2"}]})
    comp = {
        "output_column_name": "name",
        "comparison_levels": [{"sql_condition": '"name_l" = "name_r"'}, {"sql_condition": "ELSE"}],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "link_only", "comparisons": [comp]},
                applied=True,
            )
        )
        s.commit()

    with patch("fused_engine.api.routers.charts.score_pair_waterfall_from_settings", return_value={"mark": "bar"}):
        res = score_pair_chart(
            ScorePairRequest(uid_l="10", uid_r="10", src_l="s1", src_r="s2", model_version="v0001"),
            store=temp_project_store,
        )
        assert res.spec == {"mark": "bar"}

    with pytest.raises(HTTPException) as exc:
        score_pair_chart(
            ScorePairRequest(uid_l="10", uid_r="999", src_l="s1", src_r="s2", model_version="v0001"),
            store=temp_project_store,
        )
    assert exc.value.status_code == 404


def test_score_pair_chart_two_source_link_dedupe_mismatched_column_types(temp_project_store: ProjectStore) -> None:
    """Verify score_pair_chart normalizes link_dedupe -> link_and_dedupe so 2-source type widening prevents 30.5->30 truncation."""
    from fused_engine.schemas import ScorePairRequest

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id VARCHAR, age INTEGER); INSERT INTO src_a VALUES ('1', 30)")
    con.execute("CREATE TABLE src_b (unique_id VARCHAR, age DOUBLE); INSERT INTO src_b VALUES ('2', 30.5)")
    temp_project_store.write_config(
        {
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "a", "unique_id_col": "unique_id"}, {"name": "b", "unique_id_col": "unique_id"}],
        }
    )
    age_comp = {
        "output_column_name": "age",
        "comparison_levels": [
            {"sql_condition": '"age_l" IS NULL OR "age_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"age_l" = "age_r"', "m_probability": 0.9, "u_probability": 0.05},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.95},
        ],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={
                    "link_type": "link_dedupe",
                    "unique_id_column_name": "unique_id",
                    "probability_two_random_records_match": 0.05,
                    "comparisons": [age_comp],
                },
                applied=True,
            )
        )
        s.commit()

    resp = score_pair_chart(
        ScorePairRequest(uid_l="1", uid_r="2", src_l="a", src_r="b", model_version="v0001"), store=temp_project_store
    )
    spec_resp = resp.spec
    assert isinstance(spec_resp, dict)
    d_dict = spec_resp.get("data")
    ds_dict = spec_resp.get("datasets")
    d_vals = d_dict.get("values") if isinstance(d_dict, dict) else None
    rows_any = d_vals or (
        next((v for v in ds_dict.values() if isinstance(v, list)), []) if isinstance(ds_dict, dict) else []
    )
    rows = cast("list[dict[str, Any]]", rows_any)
    age_row = next(r for r in rows if r.get("column_name") == "age")
    assert age_row["comparison_vector_value"] == 0
    assert age_row["value_r"] == "30.5"
    assert float(age_row["log2_bayes_factor"]) < 0.0


def test_build_linker_chart_resolves_missing_unique_id_column_name(
    temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify _build_linker_chart resolves eff_uid when unique_id_column_name is omitted from settings_dict."""
    from fused_engine.splink_layer.predict import create_splink_linker
    from fused_engine.splink_layer.slt_scoring import prepare_widened_multisource_views

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (person_pk VARCHAR, name VARCHAR); INSERT INTO src_people VALUES ('p1', 'Alice'), ('p2', 'Alice')"
    )
    temp_project_store.write_config(
        {"link_mode": "dedupe_only", "sources": [{"name": "people", "unique_id_col": "person_pk"}]}
    )
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1", kind="em", blocking_hash="0" * 16, settings_json={"comparisons": [comp]}, applied=True
            )
        )
        s.commit()

    with (
        patch(
            "fused_engine.api.routers.charts.prepare_widened_multisource_views", wraps=prepare_widened_multisource_views
        ) as spy_widen,
        patch("fused_engine.api.routers.charts.create_splink_linker", wraps=create_splink_linker) as spy_linker,
    ):
        invalidate_cache_sync("charts")
        spec = get_chart_spec("unlinkables", store=temp_project_store).spec
        assert isinstance(spec, dict)
        assert spy_widen.call_args.kwargs["uid_col"] == "person_pk"
        assert spy_linker.call_args.kwargs["settings"]["unique_id_column_name"] == "person_pk"

    con.execute("CREATE TABLE src_other (person_pk VARCHAR, name VARCHAR); INSERT INTO src_other VALUES ('p3', 'Bob')")
    temp_project_store.write_config(
        {
            "link_mode": "link_and_dedupe",
            "sources": [
                {"name": "people", "unique_id_col": "person_pk"},
                {"name": "other", "unique_id_col": "person_pk"},
            ],
        }
    )
    with (
        patch(
            "fused_engine.api.routers.charts.prepare_widened_multisource_views", wraps=prepare_widened_multisource_views
        ) as spy_widen_ms,
        patch("fused_engine.api.routers.charts.create_splink_linker", wraps=create_splink_linker) as spy_linker_ms,
    ):
        invalidate_cache_sync("charts")
        spec_ms = get_chart_spec("unlinkables", store=temp_project_store).spec
        assert isinstance(spec_ms, dict)
        assert spy_widen_ms.call_args.kwargs["uid_col"] == "person_pk"
        assert spy_linker_ms.call_args.kwargs["settings"]["unique_id_column_name"] == "person_pk"


def _seed_chart_dispatch_project(store: ProjectStore, bhash: str) -> duckdb.DuckDBPyConnection:
    con = store.get_duckdb_connection()
    con.execute("CREATE TABLE src_empty (unique_id VARCHAR, name VARCHAR)")
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('1', 'Alice'), ('2', 'Alice'), ('3', 'Bob')"
    )
    store.write_config(
        {
            "link_mode": "dedupe_only",
            "active_blocking_hash": bhash,
            "sources": [{"name": "a", "unique_id_col": "unique_id"}],
        }
    )
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    settings = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "comparisons": [comp]}
    with store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v0001", kind="em", blocking_hash=bhash, settings_json=settings, applied=True),
                ModelVersion(version="v0002", kind="em", blocking_hash=bhash, settings_json=settings, applied=False),
            ]
        )
        s.commit()
    return con


@pytest.mark.asyncio
async def test_get_chart_spec_dispatch_histogram_completeness_and_score_pair(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /api/v1/charts/{kind} for match_weights_histogram and completeness, POST /charts/score-pair, and 404 on dead chart kinds."""
    bhash = "h_chart_00000001"
    con = _seed_chart_dispatch_project(temp_project_store, bhash)

    assert (await client.get("/api/v1/charts")).status_code == 404
    for dead_kind in ("waterfall", "precision_recall", "roc"):
        assert (await client.get(f"/api/v1/charts/{dead_kind}", params={"model_version": "v0001"})).status_code == 404

    assert (await client.get("/api/v1/charts/completeness", params={"source_name": "src_empty"})).status_code == 409
    r_comp = await client.get("/api/v1/charts/completeness", params={"source_name": "a"})
    assert r_comp.status_code == 200
    assert r_comp.json()["kind"] == "completeness"
    assert isinstance(r_comp.json()["spec"], dict)

    assert (await client.post("/api/v1/charts/score-pair", json={"uid_l": "1"})).status_code == 422
    r_wf = await client.post(
        "/api/v1/charts/score-pair",
        json={"uid_l": "1", "uid_r": "2", "src_l": "a", "src_r": "a", "model_version": "v0001"},
    )
    assert r_wf.status_code == 200
    assert r_wf.json()["kind"] == "waterfall"
    assert isinstance(r_wf.json()["spec"], dict)

    r_no_sc = await client.get("/api/v1/charts/match_weights_histogram", params={"model_version": "v0001"})
    assert (r_no_sc.status_code, r_no_sc.json()["code"]) == (409, "SCORED_PAIRS_MISSING")
    con.execute(
        "CREATE TABLE scored_v0001 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); INSERT INTO scored_v0001 VALUES ('1', '2', NULL, NULL)"
    )
    assert (
        await client.get("/api/v1/charts/match_weights_histogram", params={"model_version": "v0001"})
    ).status_code == 409

    con.execute(
        "DELETE FROM scored_v0001; INSERT INTO scored_v0001 VALUES ('1', '2', 3.2, 0.9), ('1', '3', -2.5, 0.15)"
    )
    r_hist_tbl = await client.get("/api/v1/charts/match_weights_histogram", params={"model_version": "v0001"})
    assert r_hist_tbl.status_code == 200
    assert r_hist_tbl.json()["kind"] == "match_weights_histogram"
    assert isinstance(r_hist_tbl.json()["spec"], dict)

    pq_scored = temp_project_store.project_dir / "pairs" / bhash / "scored" / "v0002" / "scored_0.parquet"
    pq_scored.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 2.5 AS match_weight, 0.85 AS match_probability) TO {sql_str(pq_scored)} (FORMAT PARQUET)"
    )
    r_hist_pq = await client.get("/api/v1/charts/match_weights_histogram", params={"model_version": "v0002"})
    assert r_hist_pq.status_code == 200
    assert r_hist_pq.json()["kind"] == "match_weights_histogram"
    assert isinstance(r_hist_pq.json()["spec"], dict)


def _seed_em_truth_project(store: ProjectStore) -> duckdb.DuckDBPyConnection:
    from fused_engine.cache import invalidate_cache_sync

    invalidate_cache_sync("charts")
    bhash = "h_em_truth_00001"
    con = store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_gt (unique_id VARCHAR, name VARCHAR, cluster VARCHAR); INSERT INTO src_gt VALUES ('1', 'Alice', 'c1'), ('2', 'Alice', 'c1'), ('3', 'Bob', 'c2'), ('4', 'Bob', 'c3');"
    )
    con.execute(
        "CREATE TABLE scored_v1 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); INSERT INTO scored_v1 VALUES ('1', '2', 4.5, 0.95), ('3', '4', -2.0, 0.2);"
    )
    store.write_config(
        {
            "link_mode": "dedupe_only",
            "active_blocking_hash": bhash,
            "truth_col": "cluster",
            "sources": [{"name": "gt", "unique_id_col": "unique_id"}],
        }
    )
    tf_comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
            {
                "sql_condition": '"name_l" = "name_r"',
                "m_probability": 0.9,
                "u_probability": 0.1,
                "tf_adjustment_column": "name",
                "tf_adjustment_weight": 1.0,
            },
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    with store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash=bhash,
                settings_json={
                    "link_type": "dedupe_only",
                    "unique_id_column_name": "unique_id",
                    "comparisons": [tf_comp],
                },
                applied=True,
            )
        )
        s.commit()
    return con


@pytest.mark.asyncio
async def test_em_history_chart_and_tf_adjustment_cache_reuse(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /charts/em_history (409 + single/vconcat) and tf_adjustment cache reuse."""

    from fused_engine.cache import invalidate_cache_sync
    from fused_engine.sqlutil import sql_str

    con = _seed_em_truth_project(temp_project_store)

    from fused_engine.api.routers.charts import CHART_CATALOG

    # 1. em_history in catalog & 409 when session_charts.json absent
    assert {item.kind for item in CHART_CATALOG} == {
        "m_u_parameters",
        "match_weights",
        "parameter_estimate_comparisons",
        "em_history",
        "match_weights_histogram",
        "tf_adjustment",
        "unlinkables",
        "completeness",
        "profile_column",
    }
    r_missing = await client.get("/api/v1/charts/em_history", params={"model_version": "v1"})
    assert r_missing.status_code == 409
    assert r_missing.json()["code"] == "EM_HISTORY_UNAVAILABLE"
    assert "Run EM model training" in r_missing.json()["remediation"]

    # Single chart returns spec directly; multi-chart hoists variable params and returns vconcat with $schema
    mdir = temp_project_store.models_dir / "v1"
    mdir.mkdir(parents=True, exist_ok=True)
    sc_path = mdir / "session_charts.json"
    c_mw = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "config": {"view": {}},
        "params": [{"name": "iteration_number", "value": 3, "bind": {"input": "range", "min": 0, "max": 3, "step": 1}}],
        "transform": [{"filter": "(datum.iteration == iteration_number)"}],
        "mark": "line",
        "data": {"values": [{"iteration": 1, "w": 2.0}]},
    }
    c_mu = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "params": [{"name": "iteration_number", "value": 3, "bind": {"input": "range", "min": 0, "max": 3, "step": 1}}],
        "transform": [{"filter": "(datum.iteration == iteration_number)"}],
        "mark": "bar",
        "data": {"values": [{"iteration": 1, "m": 0.9}]},
    }
    c_lam = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "mark": "point",
        "data": {"values": [{"iter": 1, "lam": 0.05}]},
    }
    sc_path.write_text(
        json.dumps({"sessions": [{"session_index": 0, "match_weights_interactive_history_chart": c_mw}]}),
        encoding="utf-8",
    )
    invalidate_cache_sync("charts")
    r_single = await client.get("/api/v1/charts/em_history", params={"model_version": "v1"})
    assert r_single.status_code == 200
    assert r_single.json()["spec"] == c_mw

    sc_path.write_text(
        json.dumps(
            {
                "sessions": [
                    {
                        "session_index": 0,
                        "match_weights_interactive_history_chart": c_mw,
                        "m_u_values_interactive_history_chart": c_mu,
                        "probability_two_random_records_match_iteration_chart": c_lam,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    invalidate_cache_sync("charts")
    r_multi = await client.get("/api/v1/charts/em_history", params={"model_version": "v1"})
    assert r_multi.status_code == 200
    multi_spec = r_multi.json()["spec"]
    assert multi_spec["$schema"] == "https://vega.github.io/schema/vega-lite/v5.json"
    assert len(multi_spec["vconcat"]) == 3
    assert all("$schema" not in child and "config" not in child for child in multi_spec["vconcat"])
    assert [(p["name"], p["bind"]["name"]) for p in multi_spec["params"]] == [
        ("iteration_number_0", "iteration_number_0"),
        ("iteration_number_1", "iteration_number_1"),
    ]
    assert "params" not in multi_spec["vconcat"][0]
    assert multi_spec["vconcat"][0]["transform"][0]["filter"] == "(datum.iteration == iteration_number_0)"
    assert "params" not in multi_spec["vconcat"][1]
    assert multi_spec["vconcat"][1]["transform"][0]["filter"] == "(datum.iteration == iteration_number_1)"

    # 2. tf_adjustment reuses cached cache/tf_name.parquet
    tf_pq = temp_project_store.cache_dir / "tf_name.parquet"
    con.execute(
        f"COPY (SELECT 'Alice' AS name, 0.25::DOUBLE AS tf_name UNION ALL SELECT 'Bob', 0.75::DOUBLE) TO {sql_str(tf_pq)} (FORMAT PARQUET)"
    )
    r_tf = await client.get("/api/v1/charts/tf_adjustment", params={"model_version": "v1", "column": "name"})
    assert r_tf.status_code == 200
    assert table_exists(con, "tf_name")


@pytest.mark.asyncio
async def test_charts_multi_source_completeness_and_profile_column_guards(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify multi-source completeness (__all__/omitted) and profile_column column/expression routing and 422 guards."""
    from fused_engine.api.routers.charts import CHART_CATALOG
    from fused_engine.cache import invalidate_cache_sync

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_customers (unique_id VARCHAR, first_name VARCHAR, all_null VARCHAR); INSERT INTO src_customers VALUES ('1', 'Alice', NULL), ('2', 'Alicia', NULL), ('3', NULL, NULL)"
    )
    con.execute(
        "CREATE TABLE src_orders (unique_id VARCHAR, first_name VARCHAR, city VARCHAR); INSERT INTO src_orders VALUES ('10', 'Bob', 'NYC'), ('11', 'Bobby', NULL)"
    )
    con.execute("CREATE TABLE src_empty (unique_id VARCHAR, first_name VARCHAR)")
    temp_project_store.write_config(
        {
            "link_mode": "link_only",
            "sources": [
                {"name": "customers", "unique_id_col": "unique_id"},
                {"name": "orders", "unique_id_col": "unique_id"},
            ],
        }
    )

    assert any(
        item.kind == "profile_column" and item.required_params == ["source_name", "column"] for item in CHART_CATALOG
    )

    for params in ({}, {"source_name": "__all__"}):
        r_comp = await client.get("/api/v1/charts/completeness", params=params)
        assert r_comp.status_code == 200
        assert r_comp.json()["kind"] == "completeness"
        vals = r_comp.json()["spec"]["data"]["values"]
        assert {row.get("source_dataset") for row in vals} == {"customers", "orders"}
        assert "city" in {row.get("column_name") for row in vals}

    # __all__ still plots all sources even when link_mode is default dedupe_only
    temp_project_store.write_config(
        {
            "link_mode": "dedupe_only",
            "sources": [
                {"name": "customers", "unique_id_col": "unique_id"},
                {"name": "orders", "unique_id_col": "unique_id"},
            ],
        }
    )
    invalidate_cache_sync("charts")
    r_dedupe_all = await client.get("/api/v1/charts/completeness", params={"source_name": "__all__"})
    assert r_dedupe_all.status_code == 200
    assert {row.get("source_dataset") for row in r_dedupe_all.json()["spec"]["data"]["values"]} == {
        "customers",
        "orders",
    }

    r_prof_col = await client.get(
        "/api/v1/charts/profile_column", params={"source_name": "customers", "column": "first_name"}
    )
    assert r_prof_col.status_code == 200
    assert r_prof_col.json()["kind"] == "profile_column"
    assert isinstance(r_prof_col.json()["spec"].get("vconcat"), list)

    r_prof_null = await client.get(
        "/api/v1/charts/profile_column", params={"source_name": "customers", "column": "all_null"}
    )
    assert r_prof_null.status_code == 200
    assert r_prof_null.json()["spec"] == {}

    r_prof_expr = await client.get("/api/v1/charts/profile_column", params={"column": "substr(first_name, 1, 3)"})
    assert r_prof_expr.status_code == 200
    assert r_prof_expr.json()["kind"] == "profile_column"
    assert isinstance(r_prof_expr.json()["spec"].get("vconcat"), list)

    for bad_params in (
        {"source_name": "customers"},
        {"source_name": "customers", "column": "does_not_exist"},
        {"source_name": "customers", "column": "read_csv('evil.csv')"},
        {"source_name": "customers", "column": "first_name; DROP TABLE src_customers"},
        {"source_name": "customers", "column": "(SELECT first_name FROM src_orders LIMIT 1)"},
        {"source_name": "customers", "column": "count(first_name)"},
        {"source_name": "customers", "column": "CAST(first_name AS INT)"},
    ):
        r_bad = await client.get("/api/v1/charts/profile_column", params=bad_params)
        assert r_bad.status_code == 422
        assert r_bad.json()["code"] == "INVALID_PROFILE_COLUMN"
        assert "__splink__" not in r_bad.json()["detail"]

    assert (
        await client.get("/api/v1/charts/profile_column", params={"source_name": "missing_src", "column": "first_name"})
    ).status_code == 404
    assert (
        await client.get("/api/v1/charts/profile_column", params={"source_name": "src_empty", "column": "first_name"})
    ).status_code == 409


@pytest.mark.asyncio
async def test_score_pair_chart_dedupe_only_incremental_delta_and_multicolumn_tf(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify score_pair_chart resolves incremental_delta sources under _fuse_dedupe_all and tf_adjustment serves secondary TF columns."""
    invalidate_cache_sync("charts")
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_main (unique_id VARCHAR, first_name VARCHAR, surname VARCHAR); INSERT INTO src_main VALUES ('m1', 'Ada', 'Lovelace'), ('m2', 'Grace', 'Hopper')"
    )
    con.execute(
        "CREATE TABLE src_incoming_delta (unique_id VARCHAR, first_name VARCHAR, surname VARCHAR); INSERT INTO src_incoming_delta VALUES ('d1', 'Ada', 'Lovelace')"
    )
    temp_project_store.write_config(
        {
            "link_mode": "dedupe_only",
            "sources": [
                {"name": "main", "unique_id_col": "unique_id"},
                {"name": "incoming_delta", "unique_id_col": "unique_id", "incremental_delta": True},
            ],
        }
    )
    fn_sn_comp = {
        "output_column_name": "first_name_surname",
        "comparison_levels": [
            {
                "sql_condition": '("first_name_l" IS NULL OR "first_name_r" IS NULL) AND ("surname_l" IS NULL OR "surname_r" IS NULL)',
                "is_null_level": True,
            },
            {
                "sql_condition": '"first_name_l" = "first_name_r" AND "surname_l" = "surname_r"',
                "m_probability": 0.9,
                "u_probability": 0.01,
            },
            {
                "sql_condition": '"surname_l" = "surname_r"',
                "m_probability": 0.05,
                "u_probability": 0.04,
                "tf_adjustment_column": "surname",
                "tf_adjustment_weight": 1.0,
            },
            {
                "sql_condition": '"first_name_l" = "first_name_r"',
                "m_probability": 0.03,
                "u_probability": 0.05,
                "tf_adjustment_column": "first_name",
                "tf_adjustment_weight": 1.0,
            },
            {"sql_condition": "ELSE", "m_probability": 0.02, "u_probability": 0.90},
        ],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={
                    "link_type": "dedupe_only",
                    "unique_id_column_name": "unique_id",
                    "comparisons": [fn_sn_comp],
                },
                applied=True,
            )
        )
        s.commit()

    r_wf = await client.post(
        "/api/v1/charts/score-pair",
        json={"uid_l": "d1", "src_l": "incoming_delta", "uid_r": "m1", "src_r": "main", "model_version": "v1"},
    )
    assert r_wf.status_code == 200
    assert r_wf.json()["kind"] == "waterfall"
    assert isinstance(r_wf.json()["spec"], dict)

    r_tf_sn = await client.get("/api/v1/charts/tf_adjustment", params={"model_version": "v1", "column": "surname"})
    r_tf_fn = await client.get("/api/v1/charts/tf_adjustment", params={"model_version": "v1", "column": "first_name"})
    assert r_tf_sn.status_code == 200
    assert r_tf_fn.status_code == 200
    assert r_tf_fn.json()["kind"] == "tf_adjustment"


@pytest.mark.asyncio
async def test_linker_chart_cleanup_preserves_concurrent_splink_tables(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify T6-01 & PA4-A6-04: _build_linker_chart drops only its own linker tables, leaving concurrent __splink__* tables intact."""
    invalidate_cache_sync("charts")
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_only (unique_id VARCHAR, first_name VARCHAR); INSERT INTO src_only VALUES ('1', 'Ada'), ('2', 'Ada'), ('3', 'Grace')"
    )
    con.execute(
        "CREATE TABLE __splink__concurrent_active_job_table (x INT); INSERT INTO __splink__concurrent_active_job_table VALUES (42)"
    )
    temp_project_store.write_config(
        {"link_mode": "dedupe_only", "sources": [{"name": "only", "unique_id_col": "unique_id"}]}
    )
    fn_comp = {
        "output_column_name": "first_name",
        "comparison_levels": [
            {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True},
            {
                "sql_condition": '"first_name_l" = "first_name_r"',
                "m_probability": 0.9,
                "u_probability": 0.1,
                "tf_adjustment_column": "first_name",
                "tf_adjustment_weight": 1.0,
            },
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={
                    "link_type": "dedupe_only",
                    "unique_id_column_name": "unique_id",
                    "comparisons": [fn_comp],
                },
                applied=True,
            )
        )
        s.commit()

    # Simulate a table created AFTER chart starts by a concurrent worker thread before chart cleanup runs
    from fused_engine.splink_layer import training as splink_tr

    orig_gen = splink_tr.generate_unlinkables_chart

    def _gen_with_concurrent_tbl(linker: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        con.execute(
            "CREATE TABLE IF NOT EXISTS __splink__spawned_mid_chart (y INT); INSERT INTO __splink__spawned_mid_chart VALUES (7)"
        )
        return orig_gen(linker, *args, **kwargs)

    with patch("fused_engine.api.routers.charts.generate_unlinkables_chart", side_effect=_gen_with_concurrent_tbl):
        r_unl = await client.get("/api/v1/charts/unlinkables", params={"model_version": "v1"})
    assert r_unl.status_code == 200
    assert table_exists(con, "__splink__concurrent_active_job_table")
    assert table_exists(con, "__splink__spawned_mid_chart")


@pytest.mark.asyncio
async def test_charts_persisted_session_spec_em_select_params_and_error_guards(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify persisted parameter_estimate_comparisons, EM select/named-bind params, TF fallback/409, and histogram guards."""
    import json

    invalidate_cache_sync("charts")
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_c (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_c VALUES ('1', 'Ada'), ('2', 'Grace')"
    )
    temp_project_store.write_config(
        {"link_mode": "dedupe_only", "sources": [{"name": "c", "unique_id_col": "unique_id"}]}
    )
    tf_comp = {
        "output_column_name": "fn",
        "term_frequency_adjustments": True,
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={
                    "link_type": "dedupe_only",
                    "unique_id_column_name": "unique_id",
                    "comparisons": ["skip_non_dict", tf_comp],
                },
                applied=True,
            )
        )
        s.commit()

    # Missing scored_pairs -> 409; empty/null match_weight -> 409
    assert (
        await client.get("/api/v1/charts/match_weights_histogram", params={"model_version": "v1"})
    ).status_code == 409
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1', '2', NULL)"
    )
    invalidate_cache_sync("charts")
    assert (
        await client.get("/api/v1/charts/match_weights_histogram", params={"model_version": "v1"})
    ).status_code == 409

    # Persisted parameter_estimate_comparisons + EM history with selection param and pre-named bind
    mv_dir = temp_project_store.models_dir / "v1"
    mv_dir.mkdir(parents=True, exist_ok=True)
    c_sel = {"params": [{"name": "sel_pt", "select": "point"}], "mark": "point", "data": {"values": [{"x": 1}]}}
    c_named = {
        "params": [{"name": "it", "select": "point"}, {"name": "k", "bind": {"input": "range", "name": "keep_lbl"}}],
        "mark": "line",
        "encoding": {"y": {"value": 2}},
        "data": {"values": [{"x": 1}]},
    }
    (mv_dir / "session_charts.json").write_text(
        json.dumps(
            {
                "parameter_estimate_comparisons_chart": {"mark": "bar", "persisted": True},
                "sessions": [
                    {"match_weights_interactive_history_chart": c_sel, "m_u_values_interactive_history_chart": c_named}
                ],
            }
        ),
        encoding="utf-8",
    )
    invalidate_cache_sync("charts")
    r_pe = await client.get("/api/v1/charts/parameter_estimate_comparisons", params={"model_version": "v1"})
    assert r_pe.status_code == 200
    assert r_pe.json()["spec"]["persisted"] is True

    r_em = await client.get("/api/v1/charts/em_history", params={"model_version": "v1"})
    assert r_em.status_code == 200
    assert r_em.json()["spec"]["params"][0]["bind"]["name"] == "keep_lbl"

    # Unconfigured TF column -> 409 TF_COLUMN_NOT_CONFIGURED; configured via term_frequency_adjustments flag -> 200
    r_bad_tf = await client.get("/api/v1/charts/tf_adjustment", params={"model_version": "v1", "column": "missing_tf"})
    assert (r_bad_tf.status_code, r_bad_tf.json()["code"]) == (409, "TF_COLUMN_NOT_CONFIGURED")
    assert (
        await client.get("/api/v1/charts/tf_adjustment", params={"model_version": "v1", "column": "fn"})
    ).status_code == 422
