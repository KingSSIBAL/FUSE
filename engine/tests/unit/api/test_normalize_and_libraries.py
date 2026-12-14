"""Unit tests for Normalize and Libraries router endpoints and guards (/api/v1/normalize/*, /api/v1/libraries/*)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from fused_engine.cache import cache, invalidate_cache_sync

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore


def test_invalidate_normalize_marks_normalize_stale(temp_project_store: ProjectStore) -> None:
    """Verify normalize stage marked stale when synonyms mutate (ENG-API-STALE-NORM)."""
    temp_project_store.mark_stage_done("ingest")
    temp_project_store.mark_stage_done("normalize")
    assert temp_project_store.get_stage_state()["normalize"]["status"] == "done"

    temp_project_store.invalidate_downstream_stages("ingest", reason="Synonym created")
    assert temp_project_store.get_stage_state()["normalize"]["status"] == "stale"
    assert temp_project_store.get_stage_state()["normalize"]["stale_reason"] == "Synonym created"


@pytest.mark.asyncio
async def test_normalize_routes_validate_macros_and_handle_typeerror(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify normalize routes validate columns, catch TypeError as 422, preserve 403 SQL violation, and block bad saves."""
    bad_type_macro = {
        "id": "m1",
        "name": "Bad Param",
        "input_column": "name",
        "output_column": "name_c",
        "steps": [{"type": "regex_extract", "params": {"pattern": 123}}],
    }
    r_prev = await client.post(
        "/api/v1/normalize/macros/preview", json={"macro": bad_type_macro, "sample_values": ["abc"]}
    )
    assert r_prev.status_code == 422
    assert r_prev.json()["code"] == "INVALID_MACRO_DEFINITION"

    r_put_bad_col = await client.put(
        "/api/v1/normalize/macros",
        json=[{"id": "m2", "name": "Blank", "input_column": "   ", "output_column": "o", "steps": [{"type": "trim"}]}],
    )
    assert r_put_bad_col.status_code == 400
    assert r_put_bad_col.json()["code"] == "INVALID_COLUMN_NAME"

    r_put_bad_step = await client.put("/api/v1/normalize/macros", json=[bad_type_macro])
    assert r_put_bad_step.status_code == 422
    assert r_put_bad_step.json()["code"] == "INVALID_MACRO_DEFINITION"

    sql_inj_macro = {
        "id": "m3",
        "name": "SQLi",
        "input_column": "name",
        "output_column": "o",
        "steps": [{"type": "custom_sql", "params": {"sql_expression": "{col}; DROP TABLE x"}}],
    }
    r_put_sqli = await client.put(
        "/api/v1/normalize/macros", json=[sql_inj_macro], headers={"Origin": "http://tauri.localhost"}
    )
    assert r_put_sqli.status_code == 403
    assert r_put_sqli.headers.get("access-control-allow-origin") == "http://tauri.localhost"
    assert r_put_sqli.json()["code"] == "SQL_READ_ONLY_VIOLATION"
    assert r_put_sqli.json()["title"] == "Read-Only SQL Violation"
    assert temp_project_store.read_config().get("macros", []) == []

    r_prev_sqli = await client.post(
        "/api/v1/normalize/macros/preview",
        json={"macro": sql_inj_macro, "sample_values": ["abc"]},
        headers={"Origin": "http://tauri.localhost"},
    )
    assert r_prev_sqli.status_code == 403
    assert r_prev_sqli.headers.get("access-control-allow-origin") == "http://tauri.localhost"
    assert r_prev_sqli.json()["code"] == "SQL_READ_ONLY_VIOLATION"

    r_trig_bad = await client.post("/api/v1/normalize", json={"macros": [bad_type_macro]})
    assert r_trig_bad.status_code == 422
    assert r_trig_bad.json()["code"] == "INVALID_MACRO_DEFINITION"

    valid_macro = {
        "id": "m_ok",
        "name": "Clean",
        "input_column": "name",
        "output_column": "name_c",
        "steps": [{"type": "trim"}, {"type": "lower"}],
    }
    r_put_ok = await client.put("/api/v1/normalize/macros", json=[valid_macro])
    assert r_put_ok.status_code == 200


@pytest.mark.asyncio
async def test_libraries_routes_seed_export_validate_and_import(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify /libraries/synonyms, /import-csv, and /export-csv seed defaults, reject blanks, and delegate cleanly."""
    r_blank = await client.post(
        "/api/v1/libraries/synonyms", json={"category": "   ", "term": "co", "canonical": "Company"}
    )
    assert r_blank.status_code == 400
    assert r_blank.json()["code"] == "INVALID_SYNONYM"

    r_fresh_csv = await client.get("/api/v1/libraries/export-csv")
    assert r_fresh_csv.status_code == 200
    assert "text/csv" in r_fresh_csv.headers["content-type"]
    assert len(r_fresh_csv.text.strip().splitlines()) > 1

    r_create = await client.post(
        "/api/v1/libraries/synonyms", json={"category": "custom_cat", "term": "=cmd", "canonical": "Cmd"}
    )
    assert r_create.status_code == 201
    assert r_create.json()["term"] == "=cmd"

    r_list = await client.get("/api/v1/libraries/synonyms", params={"category": "custom_cat"})
    assert r_list.status_code == 200
    assert r_list.json()["total"] == 1

    r_bad_scope = await client.get("/api/v1/libraries/synonyms", params={"scope": "invalid"})
    assert r_bad_scope.status_code == 422
    assert r_bad_scope.json()["code"] == "INVALID_SYNONYM_SCOPE"

    imp_file = tmp_path / "syn_import.csv"
    imp_file.write_text("term,canonical,variants\ncorp,Corporation,corp.\n", encoding="utf-8")
    r_imp_blank = await client.post(
        "/api/v1/libraries/import-csv", params={"file_path": str(imp_file), "category": "   "}
    )
    assert r_imp_blank.status_code == 400
    assert r_imp_blank.json()["code"] == "INVALID_SYNONYM"

    r_imp = await client.post(
        "/api/v1/libraries/import-csv", params={"file_path": str(imp_file), "category": "  custom_cat  "}
    )
    assert r_imp.status_code == 200
    assert r_imp.json() == {"status": "imported", "category": "custom_cat", "count": 1}

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_bytes(b"")
    r_emp = await client.post(
        "/api/v1/libraries/import-csv", params={"file_path": str(empty_csv), "category": "custom_cat"}
    )
    assert r_emp.status_code == 422
    assert r_emp.json()["code"] == "EMPTY_FILE"

    bad_csv = tmp_path / "malformed.csv"
    bad_csv.write_text(f"term,canonical\n{'a' * 135_000},baz\n", encoding="utf-8")
    r_mal = await client.post(
        "/api/v1/libraries/import-csv", params={"file_path": str(bad_csv), "category": "custom_cat"}
    )
    assert r_mal.status_code == 422
    assert r_mal.json()["code"] == "LIBRARY_CSV_PARSE_ERROR"

    dest_csv = temp_project_store.project_dir / "exports" / "libs_out.csv"
    r_exp_file = await client.get(
        "/api/v1/libraries/export-csv", params={"category": "custom_cat", "destination_path": str(dest_csv)}
    )
    assert r_exp_file.status_code == 200
    assert r_exp_file.json()["count"] == 2
    assert "'=cmd" in dest_csv.read_text(encoding="utf-8")

    created_id = r_create.json()["id"]
    r_del = await client.delete(f"/api/v1/libraries/synonyms/{created_id}")
    assert r_del.status_code == 204

    r_del_404 = await client.delete(f"/api/v1/libraries/synonyms/{created_id}")
    assert r_del_404.status_code == 404
    assert r_del_404.json()["code"] == "SYNONYM_NOT_FOUND"

    with patch(
        "fused_engine.api.routers.libraries.SynonymStore",
        side_effect=AssertionError("must validate path before SQLite"),
    ):
        r_bad_ext = await client.get("/api/v1/libraries/export-csv", params={"destination_path": "bad.txt"})
    assert r_bad_ext.status_code == 400
    assert r_bad_ext.json()["code"] == "INVALID_EXPORT_PATH"


@pytest.mark.asyncio
async def test_normalize_row_guard_list_re2_preview_and_trigger_paths(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify __row output guard, GET /normalize/macros, RE2 preview 422, and POST /normalize 400/404/422/202."""
    row_macro = {
        "id": "m_row",
        "name": "RowOut",
        "input_column": "name",
        "output_column": " __ROW ",
        "steps": [{"type": "trim"}],
    }
    r_row = await client.put("/api/v1/normalize/macros", json=[row_macro])
    assert r_row.status_code == 400
    assert r_row.json()["code"] == "INVALID_COLUMN_NAME"

    re2_macro = {
        "id": "m_re2",
        "name": "BadRE2",
        "input_column": "name",
        "output_column": "name_c",
        "steps": [{"type": "regex_replace", "params": {"pattern": "[unclosed", "replacement": ""}}],
    }
    r_re2 = await client.post("/api/v1/normalize/macros/preview", json={"macro": re2_macro, "sample_values": ["abc"]})
    assert r_re2.status_code == 422
    assert r_re2.json()["code"] == "INVALID_MACRO_DEFINITION"

    ok_macro = {
        "id": "m_ok",
        "name": "Clean",
        "input_column": "name",
        "output_column": "name_c",
        "steps": [{"type": "trim"}],
    }
    r_put_ok = await client.put("/api/v1/normalize/macros", json=[ok_macro])
    assert r_put_ok.status_code == 200

    r_get = await client.get("/api/v1/normalize/macros")
    assert r_get.status_code == 200
    assert [m["id"] for m in r_get.json()] == ["m_ok"]

    temp_project_store.write_config({**temp_project_store.read_config(), "sources": []})
    r_empty = await client.post("/api/v1/normalize", json={})
    assert r_empty.status_code == 400
    assert r_empty.json()["code"] == "MISSING_PARAMETER"

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_people AS SELECT 1 AS __row, 'u1' AS uid, ' Alice ' AS name")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "people"}],
            "macros": [
                {
                    "id": "m_bad",
                    "name": "Bad",
                    "input_column": "name",
                    "output_column": "o",
                    "steps": [{"type": "no_such_step"}],
                }
            ],
        }
    )

    for payload, exp_status, exp_code in [
        ({"source_name": "missing_src"}, 404, "SOURCE_NOT_FOUND"),
        ({}, 422, "INVALID_MACRO_DEFINITION"),
    ]:
        r_err = await client.post("/api/v1/normalize", json=payload)
        assert r_err.status_code == exp_status
        assert r_err.json()["code"] == exp_code

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "people"}], "macros": [ok_macro]}
    )
    with patch("fused_engine.api.routers.normalize.submit_normalize_job", return_value="job_norm_1") as mock_sub:
        r_def = await client.post("/api/v1/normalize", json={"source_name": "default"})
        assert r_def.status_code == 202
        assert r_def.json()["job_id"] == "job_norm_1"
        assert mock_sub.call_args.kwargs["source_name"] == "people"

        r_auto = await client.post("/api/v1/normalize")
        assert r_auto.status_code == 202
        assert mock_sub.call_args.kwargs["source_name"] is None


@pytest.mark.asyncio
async def test_macro_and_synonym_mutations_drop_norm_views_and_parquet_and_reject_inplace_array(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify PUT /normalize/macros and synonym mutations drop norm_<src> views + cache/norm_<src>.parquet, and reject in-place VARCHAR[]."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_people AS SELECT 1 AS __row, 'u1' AS uid, 'Acme Limited' AS name")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "people", "columns": ["uid", "name"]}]}
    )

    def _seed_norm() -> Path:
        norm_pq = temp_project_store.cache_dir / "norm_people.parquet"
        norm_pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"__row": [1], "uid": ["u1"], "name": ["Acme Limited"]}), norm_pq)
        con.execute(f"CREATE OR REPLACE VIEW norm_people AS SELECT * FROM read_parquet('{norm_pq.as_posix()}')")
        temp_project_store.mark_stage_done("ingest")
        temp_project_store.mark_stage_done("normalize")
        return norm_pq

    bad_dm = [
        {
            "id": "m_dm",
            "name": "DM",
            "input_column": "name",
            "output_column": "name",
            "steps": [{"type": "double_metaphone"}],
        }
    ]
    r_bad_dm = await client.put("/api/v1/normalize/macros", json=bad_dm)
    assert r_bad_dm.status_code == 422
    assert r_bad_dm.json()["code"] == "INVALID_MACRO_DEFINITION"

    npq1 = _seed_norm()
    r_put = await client.put(
        "/api/v1/normalize/macros",
        json=[
            {"id": "m1", "name": "Trim", "input_column": "name", "output_column": "name", "steps": [{"type": "trim"}]}
        ],
    )
    assert r_put.status_code == 200
    assert not npq1.exists()
    assert con.execute("SELECT 1 FROM information_schema.tables WHERE table_name = 'norm_people'").fetchone() is None
    assert temp_project_store.get_stage_state()["normalize"]["status"] == "stale"

    npq2 = _seed_norm()
    r_syn1 = await client.post(
        "/api/v1/libraries/synonyms", json={"category": "company_suffixes", "term": "limited", "canonical": "Ltd"}
    )
    assert r_syn1.status_code == 201
    syn_id = r_syn1.json()["id"]
    assert not npq2.exists()
    assert con.execute("SELECT 1 FROM information_schema.tables WHERE table_name = 'norm_people'").fetchone() is None
    assert temp_project_store.get_stage_state()["normalize"]["status"] == "stale"

    r_syn2 = await client.post(
        "/api/v1/libraries/synonyms", json={"category": "company_suffixes", "term": "limited", "canonical": "LTD."}
    )
    assert r_syn2.status_code == 201
    assert r_syn2.json()["id"] == syn_id
    assert r_syn2.json()["canonical"] == "LTD."

    npq3 = _seed_norm()
    imp_csv = tmp_path / "ovr.csv"
    imp_csv.write_text("term,canonical\ncorporation,Corp\n", encoding="utf-8")
    r_imp = await client.post(
        "/api/v1/libraries/import-csv", params={"file_path": str(imp_csv), "category": "company_suffixes"}
    )
    assert r_imp.status_code == 200
    assert not npq3.exists()
    assert temp_project_store.get_stage_state()["normalize"]["status"] == "stale"

    npq4 = _seed_norm()
    r_del = await client.delete(f"/api/v1/libraries/synonyms/{syn_id}")
    assert r_del.status_code == 204
    assert not npq4.exists()
    assert temp_project_store.get_stage_state()["normalize"]["status"] == "stale"


@pytest.mark.asyncio
async def test_normalize_trigger_rejects_non_src_duckdb_table(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify T3-08: POST /api/v1/normalize rejects internal non-src_ DuckDB tables with 404 SOURCE_NOT_FOUND."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR)")
    r_bad = await client.post("/api/v1/normalize", json={"source_name": "scored_pairs"})
    assert r_bad.status_code == 404
    assert r_bad.json()["code"] == "SOURCE_NOT_FOUND"


@pytest.mark.asyncio
async def test_f056_libraries_import_csv_rejects_disallowed_extensions(client: AsyncClient, tmp_path: Path) -> None:
    """Verify F-056: POST /api/v1/libraries/import-csv rejects non-CSV/TSV/TAB extensions with HTTP 400 UNSUPPORTED_FORMAT."""
    conf_file = tmp_path / "evil.conf"
    conf_file.write_text("term,canonical\nsecret,leak\n", encoding="utf-8")
    resp = await client.post("/api/v1/libraries/import-csv", params={"file_path": str(conf_file), "category": "leak"})
    assert resp.status_code == 400
    assert resp.json()["code"] == "UNSUPPORTED_FORMAT"


@pytest.mark.asyncio
async def test_libraries_list_synonyms_seeds_defaults_and_validates_fields(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify GET /synonyms seeds defaults on empty DB, filters by scope/query, and validates synonym inputs."""
    del temp_project_store
    r_seed = await client.get("/api/v1/libraries/synonyms", params={"offset": 0, "limit": 5})
    assert r_seed.status_code == 200
    seed_body = r_seed.json()
    assert seed_body["total"] > 0
    assert 0 < len(seed_body["items"]) <= 5
    assert seed_body["items"][0]["scope"] == "global"

    r_proj_empty = await client.get("/api/v1/libraries/synonyms", params={"scope": "project"})
    assert r_proj_empty.status_code == 200
    assert r_proj_empty.json()["total"] == 0

    for bad_req in (
        {"category": "cat", "term": "   ", "canonical": "C"},
        {"category": "cat", "term": "t", "canonical": "   "},
    ):
        r_bad = await client.post("/api/v1/libraries/synonyms", json=bad_req)
        assert r_bad.status_code == 400
        assert r_bad.json()["code"] == "INVALID_SYNONYM"

    r_exp = await client.get("/api/v1/libraries/export-csv", params={"category": "bad/cat*?"})
    assert r_exp.status_code == 200
    assert 'filename="library_bad_cat__.csv"' in r_exp.headers["content-disposition"]

    missing_csv = tmp_path / "does_not_exist.csv"
    r_miss = await client.post(
        "/api/v1/libraries/import-csv", params={"file_path": str(missing_csv), "category": "general"}
    )
    assert r_miss.status_code == 400


@pytest.mark.asyncio
async def test_normalize_trigger_empty_macros_and_preview_outputs(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify empty explicit/config macros on trigger and valid + ReadOnlySQLViolationError preview paths."""
    from fused_engine.sqlutil import ReadOnlySQLViolationError

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_people AS SELECT 1 AS __row, 'u1' AS uid, '  hello  ' AS name")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "people"}], "macros": []})

    with patch("fused_engine.api.routers.normalize.submit_normalize_job", return_value="job_empty_1") as mock_sub:
        r_exp_empty = await client.post("/api/v1/normalize", json={"macros": []})
        assert r_exp_empty.status_code == 202
        assert mock_sub.call_args.kwargs["macros"] == []

        r_cfg_empty = await client.post("/api/v1/normalize")
        assert r_cfg_empty.status_code == 202
        assert mock_sub.call_args.kwargs["macros"] is None

    ok_macro = {
        "id": "m_up",
        "name": "TrimUpper",
        "input_column": "name",
        "output_column": "name_clean",
        "steps": [{"type": "trim"}, {"type": "upper"}],
    }
    r_prev = await client.post(
        "/api/v1/normalize/macros/preview", json={"macro": ok_macro, "sample_values": ["  hello  "]}
    )
    assert r_prev.status_code == 200
    assert r_prev.json()["output_values"] == ["HELLO"]

    with patch(
        "fused_engine.api.routers.normalize.preview_macro_transformations",
        side_effect=ReadOnlySQLViolationError("disallowed"),
    ):
        r_ro = await client.post("/api/v1/normalize/macros/preview", json={"macro": ok_macro, "sample_values": ["abc"]})
    assert r_ro.status_code == 403
    assert r_ro.json()["code"] == "SQL_READ_ONLY_VIOLATION"


@pytest.mark.asyncio
async def test_libraries_pagination_bounds_filters_and_lazy_seeding(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify /libraries/synonyms pagination bounds, category/query/scope filters, and lazy seeding."""
    del temp_project_store
    r_cat_seed = await client.get("/api/v1/libraries/synonyms", params={"category": "company_suffixes"})
    assert r_cat_seed.status_code == 200
    body = r_cat_seed.json()
    assert body["offset"] == 0
    assert body["limit"] == 50
    assert body["total"] > 0
    assert body["items"][0]["created_at"] is not None

    with patch(
        "fused_engine.libraries.SynonymStore.seed_default_libraries", side_effect=AssertionError("already seeded")
    ):
        r_missing_cat = await client.get("/api/v1/libraries/synonyms", params={"category": "no_such_cat"})
        assert r_missing_cat.status_code == 200
        assert r_missing_cat.json()["total"] == 0

    assert (await client.get("/api/v1/libraries/synonyms", params={"offset": 0, "limit": 1})).status_code == 200
    assert (
        await client.get("/api/v1/libraries/synonyms", params={"offset": 2_147_483_647, "limit": 1000})
    ).status_code == 200
    for bad in ({"offset": -1}, {"offset": 2_147_483_648}, {"limit": 0}, {"limit": 1001}):
        assert (await client.get("/api/v1/libraries/synonyms", params=bad)).status_code == 422


@pytest.mark.asyncio
async def test_libraries_mutations_cache_invalidation_and_export_responses(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify /libraries create/import/delete invalidate tables+charts caches and export returns CSV or JSON."""
    counts = {"tables": 0, "charts": 0}

    @cache(namespace="tables")
    def _c_tbl() -> int:
        counts["tables"] += 1
        return counts["tables"]

    @cache(namespace="charts")
    def _c_cht() -> int:
        counts["charts"] += 1
        return counts["charts"]

    invalidate_cache_sync()
    assert (_c_tbl(), _c_cht()) == (1, 1)

    r_create = await client.post(
        "/api/v1/libraries/synonyms",
        json={
            "category": "  my_cat  ",
            "term": "  foo  ",
            "canonical": "  Bar  ",
            "variants": ["f.", "foo."],
            "scope": "project",
        },
    )
    assert r_create.status_code == 201
    created = r_create.json()
    assert created["category"] == "my_cat"
    assert created["term"] == "foo"
    assert created["canonical"] == "Bar"
    assert created["variants"] == ["f.", "foo."]
    assert created["scope"] == "project"
    assert (_c_tbl(), _c_cht()) == (2, 2)

    r_q = await client.get("/api/v1/libraries/synonyms", params={"scope": "project", "query": "foo"})
    assert r_q.status_code == 200
    assert r_q.json()["total"] == 1
    assert r_q.json()["items"][0]["id"] == created["id"]

    imp_csv = tmp_path / "gen.csv"
    imp_csv.write_text("term,canonical\nalpha,Alpha\n", encoding="utf-8")
    r_imp = await client.post("/api/v1/libraries/import-csv", params={"file_path": str(imp_csv)})
    assert r_imp.status_code == 200
    assert r_imp.json() == {"status": "imported", "category": "general", "count": 1}
    assert (_c_tbl(), _c_cht()) == (3, 3)

    r_exp_all = await client.get("/api/v1/libraries/export-csv")
    assert r_exp_all.status_code == 200
    assert 'filename="library_all.csv"' in r_exp_all.headers["content-disposition"]

    dest = temp_project_store.project_dir / "exports" / "out_all.csv"
    r_exp_json = await client.get("/api/v1/libraries/export-csv", params={"destination_path": str(dest)})
    assert r_exp_json.status_code == 200
    assert r_exp_json.headers["content-type"].startswith("application/json")
    assert r_exp_json.json()["status"] == "exported"
    assert r_exp_json.json()["path"] == str(dest.resolve())
    assert r_exp_json.json()["count"] > 0

    assert (await client.delete(f"/api/v1/libraries/synonyms/{created['id']}")).status_code == 204
    assert (_c_tbl(), _c_cht()) == (4, 4)


@pytest.mark.asyncio
async def test_normalize_cache_invalidation_output_col_guard_preview_duckdb_err_and_view_source(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify PUT /macros invalidates caches, invalid output_column 400, preview duckdb.Error 422, and src_<view> trigger."""
    counts = {"tables": 0, "charts": 0}

    @cache(namespace="tables")
    def _c_tbl() -> int:
        counts["tables"] += 1
        return counts["tables"]

    @cache(namespace="charts")
    def _c_cht() -> int:
        counts["charts"] += 1
        return counts["charts"]

    invalidate_cache_sync()
    assert (_c_tbl(), _c_cht()) == (1, 1)

    r_bad_out = await client.put(
        "/api/v1/normalize/macros",
        json=[
            {
                "id": "m_out",
                "name": "BadOut",
                "input_column": "name",
                "output_column": "   ",
                "steps": [{"type": "trim"}],
            }
        ],
    )
    assert r_bad_out.status_code == 400
    assert r_bad_out.json()["code"] == "INVALID_COLUMN_NAME"

    r_put = await client.put(
        "/api/v1/normalize/macros",
        json=[
            {
                "id": "m_ok",
                "name": "Trim",
                "input_column": "name",
                "output_column": "name_c",
                "steps": [{"type": "trim"}],
            }
        ],
    )
    assert r_put.status_code == 200
    assert (_c_tbl(), _c_cht()) == (2, 2)

    cast_err_macro = {
        "id": "m_cast",
        "name": "CastErr",
        "input_column": "name",
        "output_column": "name_i",
        "steps": [{"type": "custom_sql", "params": {"sql_expression": "CAST({col} AS INTEGER)"}}],
    }
    r_duck_err = await client.post(
        "/api/v1/normalize/macros/preview", json={"macro": cast_err_macro, "sample_values": ["not_an_int"]}
    )
    assert r_duck_err.status_code == 422
    assert r_duck_err.json()["code"] == "INVALID_MACRO_DEFINITION"

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_view_only AS SELECT 1 AS __row, 'u1' AS uid, ' Alice ' AS name")
    with patch("fused_engine.api.routers.normalize.submit_normalize_job", return_value="job_view_norm"):
        r_view = await client.post("/api/v1/normalize", json={"source_name": "view_only"})
    assert r_view.status_code == 202
    assert r_view.json() == {"job_id": "job_view_norm", "message": "Normalization pipeline queued"}

    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "bad!src"}]})
    assert (await client.post("/api/v1/normalize", json={})).status_code == 400


@pytest.mark.asyncio
async def test_libraries_fresh_db_project_scope_no_seed_and_global_scope_seeds(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify scope='project' does not seed an empty DB, while scope='global' seeds once and avoids re-seeding."""
    del temp_project_store
    with patch(
        "fused_engine.libraries.SynonymStore.seed_default_libraries", side_effect=AssertionError("must not seed")
    ):
        r_proj = await client.get("/api/v1/libraries/synonyms", params={"scope": "project"})
        assert r_proj.status_code == 200
        assert r_proj.json()["total"] == 0

    r_glob = await client.get("/api/v1/libraries/synonyms", params={"scope": "global"})
    assert r_glob.status_code == 200
    assert r_glob.json()["total"] > 0

    with patch(
        "fused_engine.libraries.SynonymStore.seed_default_libraries", side_effect=AssertionError("already seeded")
    ):
        r_all = await client.get("/api/v1/libraries/synonyms")
        assert r_all.status_code == 200
        assert r_all.json()["total"] > 0


@pytest.mark.asyncio
async def test_normalize_uppercase_output_col_configured_without_view_and_explicit_override(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify uppercase output_column (<'__row'), configured-only source target, and explicit macros bypassing bad config."""
    ok_macro = {
        "id": "m_up",
        "name": "CleanUpperCol",
        "input_column": "name",
        "output_column": "NameClean",
        "steps": [{"type": "trim"}],
    }
    r_put = await client.put("/api/v1/normalize/macros", json=[ok_macro])
    assert r_put.status_code == 200

    bad_cfg_macro = {
        "id": "m_bad",
        "name": "Bad",
        "input_column": "name",
        "output_column": "o",
        "steps": [{"type": "no_such_step"}],
    }
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "cfg_only"}], "macros": [bad_cfg_macro]}
    )
    with patch("fused_engine.api.routers.normalize.submit_normalize_job", return_value="job_cfg_only") as mock_sub:
        r_trig = await client.post("/api/v1/normalize", json={"macros": [ok_macro]})
    assert r_trig.status_code == 202
    assert r_trig.json()["job_id"] == "job_cfg_only"
    assert mock_sub.call_args.kwargs["source_name"] is None
