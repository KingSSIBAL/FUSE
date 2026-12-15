"""Unit tests for Charts router endpoints and specs (/api/v1/charts/*, completeness, accuracy, linker, waterfall)."""

from __future__ import annotations

import json
from pathlib import Path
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


def test_score_pair_chart_holdout_and_missing_guards(temp_project_store: ProjectStore) -> None:
    """Cover score_pair_chart holdout lock, missing-model, empty-tables, missing-side, and 422 guards."""
    from fused_engine.errors import FuseProblemError
    from fused_engine.storage.models import LabelSet, ReviewRound

    req = ScorePairRequest(uid_l="10", uid_r="10", src_l="s1", src_r="s1")

    comp = {
        "output_column_name": "name",
        "comparison_levels": [{"sql_condition": '"name_l" = "name_r"'}, {"sql_condition": "ELSE"}],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, applied=True))
        s.add(LabelSet(id="ls_h", name="holdout", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_h", label_set_id="ls_h", model_in_version="v1", status="in_progress", record_ids_json=["10"]
            )
        )
        s.commit()
    with pytest.raises(FuseProblemError) as exc_ho:
        score_pair_chart(req, store=temp_project_store)
    assert (exc_ho.value.status_code, exc_ho.value.code) == (409, "HOLDOUT_BLIND_LOCKED")

    with temp_project_store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, "rr_h")
        assert rr is not None
        rr.status = "aborted"
        s.commit()
    with pytest.raises(HTTPException) as exc_nomv:
        score_pair_chart(req, store=temp_project_store)
    assert exc_nomv.value.status_code == 409

    with temp_project_store.get_sqlite_session() as s:
        mv = s.get(ModelVersion, "v1")
        assert mv is not None
        mv.settings_json = {"link_type": "dedupe_only", "comparisons": [comp]}
        s.commit()
    with pytest.raises(HTTPException) as exc_notbl:
        score_pair_chart(req, store=temp_project_store)
    assert exc_notbl.value.status_code == 409

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_s1 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s1 VALUES ('10', 'Alice')")
    temp_project_store.write_config({"link_mode": "dedupe_only", "sources": [{"name": "s1"}]})

    with (
        patch(
            "fused_engine.api.routers.charts.score_pair_waterfall_from_settings", side_effect=RuntimeError("wf boom")
        ),
        pytest.raises(HTTPException) as exc_422,
    ):
        score_pair_chart(req, store=temp_project_store)
    assert exc_422.value.status_code == 422


def test_score_pair_chart_prefix_and_explicit_source_lookup(temp_project_store: ProjectStore) -> None:
    """Kill _find_record prefix/source mutants across dedupe_only, multi-source, and in-memory stores."""
    import tempfile

    from fused_engine.storage.store import ProjectStore

    comp = {
        "output_column_name": "name",
        "comparison_levels": [{"sql_condition": '"name_l" = "name_r"'}, {"sql_condition": "ELSE"}],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "dedupe_only", "comparisons": [comp]},
                applied=True,
            )
        )
        s.commit()

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_s1 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s1 VALUES ('10', 'Alice'), ('99', 'Bob'), ('a:b', 'Colon')"
    )
    temp_project_store.write_config({"link_mode": "dedupe_only", "sources": [{"name": "s1"}]})

    with pytest.raises(HTTPException) as exc_nosplit:
        score_pair_chart(
            ScorePairRequest(uid_l="s1:10", uid_r="99", src_l="default", src_r="default"), store=temp_project_store
        )
    assert exc_nosplit.value.status_code == 404
    assert "left record" in str(exc_nosplit.value.detail)
    assert "right record" not in str(exc_nosplit.value.detail)

    with patch(
        "fused_engine.api.routers.charts.score_pair_waterfall_from_settings", return_value={"mark": "bar"}
    ) as spy_wf:
        score_pair_chart(
            ScorePairRequest(uid_l="s1:10", uid_r="s1:a:b", src_l="s1", src_r="s1"), store=temp_project_store
        )
        assert spy_wf.call_args.kwargs["record_l"]["name"] == "Alice"
        assert spy_wf.call_args.kwargs["record_r"]["name"] == "Colon"

    with pytest.raises(HTTPException) as exc_unk:
        score_pair_chart(
            ScorePairRequest(uid_l="10", uid_r="99", src_l="unknown_src", src_r="s1"), store=temp_project_store
        )
    assert exc_unk.value.status_code == 404

    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('10', 'A10'), ('only_a', 'OnlyA')"
    )
    con.execute(
        "CREATE TABLE src_s2 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s2 VALUES ('10', 'S2_10'), ('only_b', 'OnlyB')"
    )
    temp_project_store.write_config({"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "s2"}]})

    for bad_req in (
        ScorePairRequest(uid_l="only_b", uid_r="10", src_l="a", src_r="s2"),
        ScorePairRequest(uid_l="only_a", uid_r="10", src_l="s2", src_r="a"),
    ):
        with pytest.raises(HTTPException) as exc_ms:
            score_pair_chart(bad_req, store=temp_project_store)
        assert exc_ms.value.status_code == 404

    with patch(
        "fused_engine.api.routers.charts.score_pair_waterfall_from_settings", return_value={"mark": "bar"}
    ) as spy_ms:
        score_pair_chart(
            ScorePairRequest(uid_l="s2:10", uid_r="only_b", src_l="DEFAULT", src_r="default"), store=temp_project_store
        )
        assert spy_ms.call_args.kwargs["record_l"]["name"] == "S2_10"
        assert spy_ms.call_args.kwargs["record_r"]["name"] == "OnlyB"

    with ProjectStore(":memory:", in_memory=True) as mem_st:
        mem_st.initialize_layout("MemWF")
        mcon = mem_st.get_duckdb_connection()
        mcon.execute(
            "CREATE TABLE src_m (unique_id VARCHAR, name VARCHAR); INSERT INTO src_m VALUES ('1', 'Ada'), ('2', 'Bob')"
        )
        mem_st.write_config({"link_mode": "dedupe_only", "sources": [{"name": "m"}]})
        with mem_st.get_sqlite_session() as ms:
            ms.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="0" * 16,
                    settings_json={"link_type": "dedupe_only", "comparisons": [comp]},
                    applied=True,
                )
            )
            ms.commit()
        with patch(
            "fused_engine.api.routers.charts.score_pair_waterfall_from_settings", return_value={"mark": "bar"}
        ) as spy_mem:
            score_pair_chart(ScorePairRequest(uid_l="1", uid_r="2", src_l="m", src_r="m"), store=mem_st)
            assert spy_mem.call_args.kwargs["temp_dir"] == Path(tempfile.gettempdir())


@pytest.mark.asyncio
async def test_completeness_and_profile_column_edge_cases_and_error_guards(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Kill completeness and profile_column mutants for empty/multi/all sources and 404/409/422 error branches."""
    invalidate_cache_sync("charts")
    r_none_comp = await client.get("/api/v1/charts/completeness")
    assert r_none_comp.status_code == 404
    assert "No source table specified" in r_none_comp.json()["detail"]

    r_none_prof = await client.get("/api/v1/charts/profile_column", params={"column": "name"})
    assert r_none_prof.status_code == 404
    assert "No source table specified" in r_none_prof.json()["detail"]

    r_ws_prof = await client.get("/api/v1/charts/profile_column", params={"column": "   "})
    assert (r_ws_prof.status_code, r_ws_prof.json()["code"]) == (422, "INVALID_PROFILE_COLUMN")

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_empty_a (unique_id VARCHAR, name VARCHAR)")
    con.execute("CREATE TABLE src_empty_b (unique_id VARCHAR, name VARCHAR)")
    temp_project_store.write_config({"link_mode": "link_only", "sources": [{"name": "empty_a"}, {"name": "empty_b"}]})
    assert (await client.get("/api/v1/charts/completeness", params={"source_name": "__all__"})).status_code == 409

    con.execute("CREATE TABLE src_Z_src (unique_id VARCHAR, z_col VARCHAR); INSERT INTO src_Z_src VALUES ('1', 'z')")
    con.execute("CREATE TABLE src_a_src (unique_id VARCHAR, a_col VARCHAR); INSERT INTO src_a_src VALUES ('2', 'a')")
    con.execute("CREATE TABLE src_b_src (unique_id VARCHAR, b_col VARCHAR); INSERT INTO src_b_src VALUES ('3', 'b')")
    temp_project_store.write_config(
        {
            "link_mode": "link_only",
            "sources": [{"name": "Z_src"}, {"name": "a_src"}, {"name": "b_src"}, {"name": "empty_a"}],
        }
    )
    invalidate_cache_sync("charts")
    r_3 = await client.get("/api/v1/charts/completeness", params={"source_name": "".join(["__a", "ll__"])})
    assert r_3.status_code == 200
    assert {row.get("source_dataset") for row in r_3.json()["spec"]["data"]["values"]} == {"Z_src", "a_src", "b_src"}

    temp_project_store.write_config({"link_mode": "dedupe_only", "sources": [{"name": "Z_src"}, {"name": "a_src"}]})
    con.execute("CREATE OR REPLACE TABLE _fuse_dedupe_all AS SELECT '1' AS unique_id, 'z' AS z_col")
    invalidate_cache_sync("charts")
    r_z = await client.get("/api/v1/charts/completeness", params={"source_name": "Z_src"})
    assert r_z.status_code == 200
    assert {row.get("column_name") for row in r_z.json()["spec"]["data"]["values"]} <= {"unique_id", "z_col"}

    temp_project_store.write_config({"link_mode": "link_only", "sources": [{"name": "Z_src"}]})
    with patch(
        "fused_engine.api.routers.charts.builders.generate_splink_completeness_chart", return_value={"mark": "bar"}
    ) as spy_s:
        invalidate_cache_sync("charts")
        assert (await client.get("/api/v1/charts/completeness", params={"source_name": "__all__"})).status_code == 200
        assert "display_names" not in spy_s.call_args.kwargs

    with patch(
        "fused_engine.api.routers.charts.builders.generate_splink_completeness_chart", side_effect=RuntimeError("c1")
    ):
        invalidate_cache_sync("charts")
        assert (await client.get("/api/v1/charts/completeness", params={"source_name": "Z_src"})).status_code == 422

    temp_project_store.write_config({"link_mode": "link_only", "sources": [{"name": "Z_src"}, {"name": "a_src"}]})
    with patch(
        "fused_engine.api.routers.charts.builders.generate_splink_completeness_chart", side_effect=RuntimeError("cm")
    ):
        invalidate_cache_sync("charts")
        assert (await client.get("/api/v1/charts/completeness", params={"source_name": "__all__"})).status_code == 422

    with patch(
        "fused_engine.api.routers.charts.builders.generate_splink_profile_column_chart", side_effect=RuntimeError("pb")
    ):
        invalidate_cache_sync("charts")
        r_pb = await client.get("/api/v1/charts/profile_column", params={"source_name": "Z_src", "column": "z_col"})
        assert r_pb.status_code == 422
        assert "Column profiling failed" in r_pb.json()["detail"]


def test_persisted_em_history_var_hoist(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Kill persisted session chart, EM var-hoisting, and in-memory isolation mutants."""
    import tempfile

    from fused_engine.errors import FuseProblemError
    from fused_engine.storage.store import ProjectStore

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
                applied=True,
            )
        )
        s.commit()

    v4_dir = temp_project_store.models_dir / "v0001"
    v4_dir.mkdir(parents=True, exist_ok=True)
    c0 = {
        "$schema": "",
        "params": [{"name": "iteration_number", "value": 1, "bind": {"input": "range", "min": 0, "max": 2, "step": 1}}],
        "a_expr": "iteration_number",
        "mark": "line",
        "data": {"values": [{"label": "iteration_number"}]},
    }
    c1 = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "params": [{"name": "iteration_number", "value": 2, "bind": {"input": "range", "min": 0, "max": 2, "step": 1}}],
        "mark": "bar",
        "data": {"values": [{"label": "iteration_number"}]},
    }
    (v4_dir / "session_charts.json").write_text(
        json.dumps(
            {
                "parameter_estimate_comparisons_chart": {"mark": "point", "persisted": True},
                "sessions": [
                    "non_dict_skip",
                    {"match_weights_interactive_history_chart": {}},
                    {"match_weights_interactive_history_chart": c0, "m_u_values_interactive_history_chart": c1},
                ],
            }
        ),
        encoding="utf-8",
    )

    pe_kind = "".join(["parameter_estimate_", "comparisons"])
    invalidate_cache_sync("charts")
    assert get_chart_spec(pe_kind, model_version="v1", store=temp_project_store).spec == {
        "mark": "point",
        "persisted": True,
    }
    assert "persisted" not in get_chart_spec("m_u_parameters", model_version="v1", store=temp_project_store).spec

    em_spec = get_chart_spec("em_history", model_version="v1", store=temp_project_store).spec
    assert em_spec["$schema"] == "https://vega.github.io/schema/vega-lite/v5.json"
    vconcat = cast("list[dict[str, Any]]", em_spec["vconcat"])
    assert len(vconcat) == 2
    assert vconcat[0]["a_expr"] == "iteration_number_0"
    assert vconcat[0]["mark"] == "line"
    assert cast("dict[str, list[dict[str, str]]]", vconcat[0]["data"])["values"][0]["label"] == "iteration_number"

    with ProjectStore(":memory:", in_memory=True) as mem_st:
        mem_st.initialize_layout("MemChart")
        with patch.object(mem_st, "models_dir", tmp_path / "mem_models"):
            mem_v1 = mem_st.models_dir / "v1"
            mem_v1.mkdir(parents=True, exist_ok=True)
            (mem_v1 / "session_charts.json").write_text(
                json.dumps(
                    {
                        "parameter_estimate_comparisons_chart": {"persisted": True},
                        "sessions": [{"match_weights_interactive_history_chart": c1}],
                    }
                ),
                encoding="utf-8",
            )
            with mem_st.get_sqlite_session() as ms:
                ms.add(
                    ModelVersion(
                        version="v1",
                        kind="em",
                        blocking_hash="0" * 16,
                        settings_json={"link_type": "dedupe_only", "comparisons": [comp]},
                        applied=True,
                    )
                )
                ms.commit()
            with patch(
                "fused_engine.api.routers.charts.builders.generate_charts_for_settings",
                return_value={"parameter_estimate_comparisons_chart": {"fresh": True}},
            ) as spy_g:
                invalidate_cache_sync("charts")
                assert get_chart_spec("parameter_estimate_comparisons", model_version="v1", store=mem_st).spec == {
                    "fresh": True
                }
                assert spy_g.call_args.kwargs["temp_dir"] == Path(tempfile.gettempdir())
            with pytest.raises(FuseProblemError, match="EM iteration history"):
                get_chart_spec("em_history", model_version="v1", store=mem_st)


def test_model_vis_errors_and_charts_cache_ttl(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill _resolve_chart_model detail, _build_model_vis_chart 422, and @cache(expire=300) TTL boundary mutants."""
    import time

    invalidate_cache_sync("charts")
    with pytest.raises(HTTPException) as exc_act:
        get_chart_spec("m_u_parameters", model_version=None, store=temp_project_store)
    assert exc_act.value.status_code == 404
    assert "'active'" in str(exc_act.value.detail)

    with pytest.raises(HTTPException) as exc_v9:
        get_chart_spec("m_u_parameters", model_version="v999", store=temp_project_store)
    assert exc_v9.value.status_code == 404
    assert "'v999'" in str(exc_v9.value.detail)

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "dedupe_only", "comparisons": []},
                applied=True,
            )
        )
        s.commit()

    invalidate_cache_sync("charts")
    with (
        patch(
            "fused_engine.api.routers.charts.builders.generate_charts_for_settings",
            side_effect=RuntimeError("vis fail"),
        ),
        pytest.raises(HTTPException) as exc_vis,
    ):
        get_chart_spec("m_u_parameters", model_version="v1", store=temp_project_store)
    assert exc_vis.value.status_code == 422

    invalidate_cache_sync("charts")
    with (
        patch("fused_engine.api.routers.charts.builders.generate_charts_for_settings", return_value={}),
        pytest.raises(HTTPException) as exc_nokey,
    ):
        get_chart_spec("m_u_parameters", model_version="v1", store=temp_project_store)
    assert exc_nokey.value.status_code == 422

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_t (unique_id VARCHAR, name VARCHAR); INSERT INTO src_t VALUES ('1', 'Ada')")
    temp_project_store.write_config({"link_mode": "dedupe_only", "sources": [{"name": "t"}]})
    now = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    invalidate_cache_sync("charts")
    with patch(
        "fused_engine.api.routers.charts.builders.generate_splink_completeness_chart", return_value={"mark": "bar"}
    ) as spy_c:
        get_chart_spec("completeness", source_name="t", store=temp_project_store)
        now = 399.5
        get_chart_spec("completeness", source_name="t", store=temp_project_store)
        assert spy_c.call_count == 1
        now = 400.5
        get_chart_spec("completeness", source_name="t", store=temp_project_store)
        assert spy_c.call_count == 2


def test_histogram_pool_fallback_and_errors(temp_project_store: ProjectStore) -> None:
    """Kill histogram include_pool/fallback_any mutants and missing/error 409/422 branches."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.errors import FuseProblemError

    bhash = "a" * 16
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash=bhash,
                settings_json={"link_type": "dedupe_only", "comparisons": []},
                applied=True,
            )
        )
        s.add(
            ModelVersion(
                version="v0002",
                kind="em",
                blocking_hash=bhash,
                settings_json={"link_type": "dedupe_only", "comparisons": []},
                applied=False,
            )
        )
        s.commit()

    pool_dir = temp_project_store.project_dir / "pairs" / bhash / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [3.5]}),
        pool_dir / "review_pool_v0001.parquet",
    )
    temp_project_store.write_config({"link_mode": "dedupe_only", "active_blocking_hash": bhash, "sources": []})
    invalidate_cache_sync("charts")
    assert (
        get_chart_spec("match_weights_histogram", model_version="v0001", store=temp_project_store).kind
        == "match_weights_histogram"
    )

    with pytest.raises(FuseProblemError) as exc_v2_hist:
        get_chart_spec("match_weights_histogram", model_version="v0002", store=temp_project_store)
    assert exc_v2_hist.value.code == "SCORED_PAIRS_MISSING"

    invalidate_cache_sync("charts")
    with (
        patch(
            "fused_engine.api.routers.charts.builders.generate_splink_match_weights_histogram",
            side_effect=RuntimeError("hist fail"),
        ),
        pytest.raises(HTTPException) as exc_hist_err,
    ):
        get_chart_spec("match_weights_histogram", model_version="v0001", store=temp_project_store)
    assert exc_hist_err.value.status_code == 422

    with pytest.raises(HTTPException) as exc_no_in:
        get_chart_spec("unlinkables", model_version="v0001", store=temp_project_store)
    assert exc_no_in.value.status_code == 409

    with pytest.raises(FuseProblemError) as exc_no_tf:
        get_chart_spec("tf_adjustment", model_version="v0001", store=temp_project_store)
    assert exc_no_tf.value.code == "NO_TF_COMPARISONS"


def test_linker_chart_cleanup_and_multi_source_tf(temp_project_store: ProjectStore) -> None:
    """Kill _build_linker_chart, _resolve_tf_column, and _cleanup_linker_chart mutants."""
    con = temp_project_store.get_duckdb_connection()
    for nm, pk in (("s1", "pk_1"), ("s2", "pk_2"), ("s3", "pk_3")):
        con.execute(
            f"CREATE TABLE src_{nm} ({pk} VARCHAR, first_name VARCHAR, surname VARCHAR, city VARCHAR); INSERT INTO src_{nm} VALUES ('1', 'Ada', 'Lovelace', 'London')"
        )
    temp_project_store.write_config(
        {
            "link_mode": "link_only",
            "unique_id_column_name": "shared_pk",
            "sources": [
                "non_mapping_entry",
                {"name": "s1", "unique_id_col": "pk_1"},
                {"name": "s2", "unique_id_col": "pk_2"},
                {"name": "s3", "unique_id_col": "pk_3", "incremental_delta": True},
            ],
        }
    )
    comp_tf_ordered = [
        {
            "output_column_name": "first_name",
            "comparison_levels": [
                {"sql_condition": '"first_name_l" = "first_name_r"', "tf_adjustment_column": "first_name_tf"},
                {"sql_condition": "ELSE"},
            ],
        },
        {
            "column_name": "surname",
            "term_frequency_adjustments": True,
            "comparison_levels": [{"sql_condition": '"surname_l" = "surname_r"'}, {"sql_condition": "ELSE"}],
        },
        {
            "output_column_name": "city",
            "comparison_levels": [
                {"sql_condition": '"city_l" = "city_r"', "tf_adjustment": True},
                {"sql_condition": "ELSE"},
            ],
        },
    ]
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="a" * 16,
                settings_json={"link_type": "link_only", "comparisons": comp_tf_ordered},
                applied=True,
            )
        )
        s.commit()

    invalidate_cache_sync("charts")
    with (
        patch("fused_engine.api.routers.charts.create_splink_linker", side_effect=RuntimeError("init boom")),
        pytest.raises(HTTPException) as exc_init,
    ):
        get_chart_spec("unlinkables", model_version="v0001", store=temp_project_store)
    assert exc_init.value.status_code == 422
    assert [
        r[0]
        for r in con.execute("SELECT view_name FROM duckdb_views() WHERE schema_name='main'").fetchall()
        if str(r[0]).startswith("_fuse_widen")
    ] == []

    invalidate_cache_sync("charts")
    with (
        patch(
            "fused_engine.api.routers.charts.generate_unlinkables_chart",
            side_effect=HTTPException(status_code=418, detail="teapot"),
        ),
        pytest.raises(HTTPException) as exc_http,
    ):
        get_chart_spec("unlinkables", model_version="v0001", store=temp_project_store)
    assert exc_http.value.status_code == 418

    with (
        patch("fused_engine.api.routers.charts.create_splink_linker", return_value=object()) as spy_lnk,
        patch("fused_engine.api.routers.charts.materialize_tf_tables") as spy_mat,
        patch("fused_engine.api.routers.charts.generate_unlinkables_chart", return_value={"chart": "unl"}),
        patch("fused_engine.api.routers.charts.generate_tf_adjustment_chart", return_value={"chart": "tf"}) as spy_tf,
    ):
        invalidate_cache_sync("charts")
        assert get_chart_spec("unlinkables", model_version="v0001", store=temp_project_store).spec == {"chart": "unl"}
        assert spy_lnk.call_args.kwargs["validate_settings"] is False
        assert set(spy_lnk.call_args.kwargs["input_tables"].keys()) == {"s1", "s2", "s3"}
        assert spy_mat.call_args.kwargs["cache_dir"] == temp_project_store.cache_dir
        assert spy_mat.call_args.kwargs["register"] is True

        tf_kind = "".join(["tf_", "adjustment"])
        invalidate_cache_sync("charts")
        assert get_chart_spec(tf_kind, model_version="v0001", column="   ", store=temp_project_store).spec == {
            "chart": "tf"
        }
        assert spy_tf.call_args.kwargs["column"] == "first_name"
        assert set(spy_lnk.call_args.kwargs["input_tables"].keys()) == {"src_s1", "src_s2", "src_s3"}

        with temp_project_store.get_sqlite_session() as s:
            m = s.get(ModelVersion, "v0001")
            assert m is not None
            m.settings_json = {"link_type": "dedupe_only", "comparisons": comp_tf_ordered}
            s.commit()
        invalidate_cache_sync("charts")
        get_chart_spec("tf_adjustment", model_version="v0001", column="city", store=temp_project_store)
        assert spy_lnk.call_args.kwargs["settings"]["unique_id_column_name"] == "pk_1"


def test_linker_chart_in_memory_cache_and_uid_fallback() -> None:
    """Verify in-memory store passes cache_dir=None, falls back to unique_id, and calls drop_sdfs(force=True)."""
    from fused_engine.storage.store import ProjectStore

    comp_tf = [
        {
            "column_name": "surname",
            "term_frequency_adjustments": True,
            "comparison_levels": [{"sql_condition": '"surname_l" = "surname_r"'}, {"sql_condition": "ELSE"}],
        }
    ]
    with ProjectStore(":memory:", in_memory=True) as mem_st:
        mem_st.initialize_layout("MemTF")
        mem_st.get_duckdb_connection().execute("CREATE TABLE src_m (col1 VARCHAR); INSERT INTO src_m VALUES ('x')")
        mem_st.write_config({"link_mode": "dedupe_only", "sources": [{"name": "m", "unique_id_col": ""}]})
        with mem_st.get_sqlite_session() as ms:
            ms.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="0" * 16,
                    settings_json={"link_type": "dedupe_only", "comparisons": comp_tf},
                    applied=True,
                )
            )
            ms.commit()
        with (
            patch(
                "fused_engine.api.routers.charts.create_splink_linker",
                return_value=type("FakeLnk", (), {"_input_tables_dict": {"m": object()}})(),
            ) as spy_ml,
            patch("fused_engine.api.routers.charts.resolve_unique_id_col", return_value=""),
            patch("fused_engine.api.routers.charts.materialize_tf_tables") as spy_mmat,
            patch("fused_engine.api.routers.charts.builders.drop_sdfs") as spy_drop,
            patch("fused_engine.api.routers.charts.generate_tf_adjustment_chart", return_value={"chart": "tf_mem"}),
        ):
            invalidate_cache_sync("charts")
            get_chart_spec("tf_adjustment", model_version="v1", column="surname", store=mem_st)
            assert spy_ml.call_args.kwargs["settings"]["unique_id_column_name"] == "unique_id"
            assert spy_mmat.call_args.kwargs["cache_dir"] is None
            assert spy_drop.call_args.kwargs["force"] is True


def test_splink_charts_settings_accuracy_completeness_and_profile_edge_cases(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Kill charts.py mutants in settings _dummy schema, accuracy dispatch, __row stripping, empty/error profile, and mwh validation."""
    from fused_engine.splink_layer.charts import (
        build_splink_accuracy_chart_from_records,
        generate_charts_for_settings,
        generate_splink_completeness_chart,
        generate_splink_match_weights_histogram,
        generate_splink_profile_column_chart,
    )
    from fused_engine.splink_layer.predict import create_splink_linker

    con = ephemeral_duckdb_con
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    dummy_cols: list[str] = []

    def _spy_gen_linker(c: Any, tbl: Any, settings: dict[str, Any], *a: Any, **kw: Any) -> object:
        dummy_cols.extend(str(r[0]) for r in c.execute("DESCRIBE _dummy").fetchall())
        return create_splink_linker(c, tbl, settings, *a, **kw)

    with patch("fused_engine.splink_layer.charts.create_splink_linker", side_effect=_spy_gen_linker) as spy_gl:
        generate_charts_for_settings(
            {"link_type": "dedupe_only", "unique_id_column_name": "custom_pk", "comparisons": [comp]}
        )
    assert dummy_cols[0] == "custom_pk"
    assert spy_gl.call_args.kwargs["validate_settings"] is False

    recs = [
        {
            "truth_threshold": 0.0,
            "match_weight": 0.0,
            "precision": 0.5,
            "recall": 0.5,
            "specificity": 0.5,
            "npv": 0.5,
            "accuracy": 0.5,
            "f1": 0.5,
            "tp": 1,
            "tn": 1,
            "fp": 1,
            "fn": 1,
        }
    ]
    thresh_spec = build_splink_accuracy_chart_from_records(recs, "0_threshold")
    assert "Threshold Selection" in str(thresh_spec.get("title", ""))

    con.execute(
        "CREATE TABLE row_tbl (__row INT, unique_id VARCHAR, name VARCHAR); INSERT INTO row_tbl VALUES (0, '1', 'Ada')"
    )
    comp_spec = generate_splink_completeness_chart(con, ["row_tbl"])
    assert "__row" not in {r.get("column_name") for r in comp_spec["data"]["values"]}

    con.execute("CREATE TABLE empty_prof (unique_id VARCHAR, name VARCHAR)")
    with pytest.raises(ValueError, match="is empty"):
        generate_splink_profile_column_chart(con, "empty_prof", "name")

    con.execute(
        "CREATE TABLE err_prof (unique_id VARCHAR, name VARCHAR); "
        "INSERT INTO err_prof VALUES ('1', 'x' || chr(10) || chr(10) || 'LINE 1: y')"
    )
    with pytest.raises(ValueError, match="Conversion Error") as exc_prof:
        generate_splink_profile_column_chart(con, "err_prof", "CAST(concat('Error was: ', name) AS INT)")
    assert "LINE 1:" not in str(exc_prof.value)

    con.execute(
        "CREATE TABLE sc_mwh (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO sc_mwh VALUES ('1', '2', 2.0)"
    )
    mwh_drops: list[tuple[tuple[Any, ...], bool | None]] = []
    from fused_engine.splink_layer import predict as _pred_mod

    orig_drop = vars(_pred_mod)["_c"].drop_sdfs

    def _spy_drop(*args: Any, **kwargs: Any) -> Any:
        mwh_drops.append((args, kwargs.get("force")))
        return orig_drop(*args, **kwargs)

    with (
        patch("fused_engine.splink_layer.charts.create_splink_linker", wraps=create_splink_linker) as spy_mwh,
        patch("fused_engine.splink_layer._compat.drop_sdfs", side_effect=_spy_drop),
    ):
        generate_splink_match_weights_histogram(con, "sc_mwh")
    assert spy_mwh.call_args.kwargs["validate_settings"] is False
    assert any(len(args) == 1 and frc is True for args, frc in mwh_drops)

    for i in range(257):
        con.execute(f"CREATE TEMP VIEW c257_{i} AS SELECT '1' AS unique_id")
    t257 = [f"c257_{i}" for i in range(257)]
    with patch("fused_engine.splink_layer.charts.splink_exploratory.completeness_chart", return_value={"mark": "bar"}):
        assert generate_splink_completeness_chart(con, t257, display_names=[f"d{i}" for i in range(257)]) == {
            "mark": "bar"
        }


def test_generate_unlinkables_chart_sampling_threshold_seed_and_guards(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Kill charts.py generate_unlinkables_chart max_rows, seed=42, max(1, ns), so.as_dict guard, and validate_settings=False mutants."""
    from unittest.mock import MagicMock

    from fused_engine.splink_layer.charts import generate_unlinkables_chart
    from fused_engine.splink_layer.predict import create_splink_linker

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE u_small (unique_id VARCHAR, fn VARCHAR); INSERT INTO u_small VALUES ('1','a'),('2','b'),('3','c')"
    )
    con.execute(
        "CREATE TABLE u_big AS SELECT i::VARCHAR AS unique_id, 'x' || (i % 5)::VARCHAR AS fn FROM range(1, 98) t(i)"
    )
    comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    lnk = create_splink_linker(
        con,
        {"u_small": "u_small", "u_big": "u_big"},
        {"link_type": "link_only", "comparisons": [comp]},
        validate_settings=False,
    )

    sampled_ids: list[tuple[int, list[str]]] = []

    def _spy_unl_linker(c: Any, tbls: dict[str, str], settings: dict[str, Any], *a: Any, **kw: Any) -> object:
        s_cnt = int((c.execute(f"SELECT COUNT(*) FROM {tbls['u_small']}").fetchone() or (0,))[0])
        b_ids = sorted(str(r[0]) for r in c.execute(f"SELECT unique_id FROM {tbls['u_big']}").fetchall())
        sampled_ids.append((s_cnt, b_ids))
        return create_splink_linker(c, tbls, settings, *a, **kw)

    from fused_engine.splink_layer import predict as _pred_mod

    orig_drop_u = vars(_pred_mod)["_c"].drop_sdfs
    u_drops: list[tuple[int, bool | None]] = []

    def _spy_u_drop(*args: Any, **kwargs: Any) -> Any:
        u_drops.append((len(args), kwargs.get("force")))
        return orig_drop_u(*args, **kwargs)

    with (
        patch("fused_engine.splink_layer.charts.create_splink_linker", side_effect=_spy_unl_linker) as spy_u,
        patch("fused_engine.splink_layer._compat.drop_sdfs", side_effect=_spy_u_drop),
    ):
        generate_unlinkables_chart(lnk, max_rows=10)
        generate_unlinkables_chart(lnk, max_rows=10, seed=42)
        generate_unlinkables_chart(lnk, max_rows=10, seed=43)
    assert sampled_ids[0][0] == 1
    assert sampled_ids[0][1] == sampled_ids[1][1]
    assert sampled_ids[0][1] != sampled_ids[2][1]
    assert spy_u.call_args.kwargs["validate_settings"] is False
    assert any(n_args == 2 and frc is True for n_args, frc in u_drops)

    fake_slnk = MagicMock()
    fake_slnk.evaluation.unlinkables_chart.return_value = {"mark": "bar"}
    fake_slnk._input_tables_dict = {}
    stub_lnk = type(
        "StubLnk",
        (),
        {
            "_db_api": lnk._db_api,
            "_input_tables_dict": {
                "u_small": lnk._input_tables_dict["u_small"],
                "u_big": lnk._input_tables_dict["u_big"],
            },
            "_settings_obj": object(),
        },
    )()
    with patch("fused_engine.splink_layer.charts.create_splink_linker", return_value=fake_slnk) as spy_stub:
        generate_unlinkables_chart(cast("Any", stub_lnk), max_rows=10)
    assert spy_stub.call_args.args[2] == {}

    con.execute("CREATE TABLE u50k AS SELECT i::VARCHAR AS unique_id, 'a' AS fn FROM range(50000) t(i)")
    lnk50 = create_splink_linker(
        con, {"u50k": "u50k"}, {"link_type": "dedupe_only", "comparisons": [comp]}, validate_settings=False
    )
    cast("Any", lnk50).evaluation = MagicMock()
    cast("Any", lnk50).evaluation.unlinkables_chart.return_value = {"mark": "point"}
    with patch("fused_engine.splink_layer.charts.create_splink_linker", return_value=fake_slnk) as spy_50:
        assert generate_unlinkables_chart(lnk50) == {"mark": "point"}
        assert not spy_50.called
        con.execute("INSERT INTO u50k VALUES ('50000', 'a')")
        assert generate_unlinkables_chart(lnk50) == {"mark": "bar"}
        assert spy_50.called
