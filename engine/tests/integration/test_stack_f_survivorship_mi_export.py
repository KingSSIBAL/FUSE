"""Integration tests for Stack F: FD-MPD golden-record survivorship, OWASP sanitization, GUILD lineage, and M=20 Rubin MI export."""

from __future__ import annotations

import csv
import json
import math
import threading
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import duckdb
import pytest

from fused_engine import export as exp
from fused_engine.ingest import ensure_excel_extension
from fused_engine.jobs.context import JobContext
from fused_engine.schemas import SurvivorshipConfig

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore

_MALICIOUS_FORMULAS = ("=CMD|' /C calc'!A0", "+1+1", "-2+3", "@SUM(1+1)")


def _seed_stack_f_project(store: ProjectStore) -> None:
    con = store.get_duckdb_connection()
    con.execute(
        """
        CREATE OR REPLACE TABLE clusters (
            cluster_id VARCHAR,
            unique_id VARCHAR,
            source_dataset VARCHAR,
            postcode VARCHAR,
            city VARCHAR,
            region VARCHAR,
            note VARCHAR
        )
        """
    )
    rows = [
        ("c1", "u1", "registry", "10001", "New York", "CA", "=CMD|' /C calc'!A0"),
        ("c1", "u2", "crm", "10001", "Brooklyn", "NY", "=CMD|' /C calc'!A0"),
        ("c1", "u3", "legacy", "90210", "New York", "CA", "benign"),
        ("c2", "u4", "registry", "10001", "New York", "NY", "+1+1"),
        ("c2", "u7", "crm", "10001", "New York", "NY", "+1+1"),
        ("c3", "u5", "crm", "90210", "Beverly Hills", "CA", "-2+3"),
        ("c4", "u6", "registry", "94107", "San Francisco", "CA", "@SUM(1+1)"),
    ]
    con.executemany("INSERT INTO clusters VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute(
        """
        CREATE OR REPLACE TABLE scored_pairs (
            unique_id_l VARCHAR,
            unique_id_r VARCHAR,
            source_dataset_l VARCHAR,
            source_dataset_r VARCHAR,
            match_probability DOUBLE,
            match_weight DOUBLE
        )
        """
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("u1", "u2", "registry", "crm", 0.65, 0.9),
            ("u2", "u3", "crm", "legacy", 0.45, -0.3),
            ("u1", "u4", "registry", "registry", 0.30, -1.2),
            ("u5", "u6", "crm", "registry", 0.55, 0.3),
        ],
    )
    surv = SurvivorshipConfig(
        enabled=True,
        default_strategy="medoid",
        source_priority=["registry", "crm", "legacy"],
        column_strategies={"note": "source_priority"},
        fd_groups=[["postcode", "city", "region"]],
        conflict_audit=True,
    )
    cfg = store.read_config()
    cfg["sources"] = [{"name": "registry"}, {"name": "crm"}, {"name": "legacy"}]
    cfg["survivorship"] = surv.model_dump(mode="json")
    store.write_config(cfg)


@pytest.mark.integration
def test_golden_records_export_parquet_csv_xlsx_owasp_and_lineage(temp_project_store: ProjectStore) -> None:
    _seed_stack_f_project(temp_project_store)

    # 1. Parquet golden-record export with conflict audit + OWASP sanitization + .lineage.json
    pq_ctx = JobContext(
        "j_gold_pq",
        "export",
        {
            "export_type": "golden_records",
            "format": "parquet",
            "destination_path": "golden.parquet",
            "sanitize_formulas": True,
        },
        temp_project_store,
        threading.Event(),
    )
    pq_path = exp.execute_clusters_export_job(pq_ctx)
    assert pq_path.is_file()

    check_con = duckdb.connect()
    try:
        pq_rows = check_con.execute(
            f"SELECT cluster_id, cluster_size, postcode, city, region, note, conflict_count, conflicted_columns, conflict_audit_json FROM read_parquet('{pq_path.as_posix()}') ORDER BY cluster_id"
        ).fetchall()
    finally:
        check_con.close()

    by_cid = {r[0]: r for r in pq_rows}
    assert set(by_cid) == {"c1", "c2", "c3", "c4"}
    # FD-MPD repair on c1 prevents franken-record ("10001", "New York", "CA") -> ("10001", "New York", "NY")
    assert by_cid["c1"][1:5] == (3, "10001", "New York", "NY")
    assert by_cid["c1"][6] >= 3
    assert "postcode" in by_cid["c1"][7]
    assert json.loads(by_cid["c1"][8])

    # Every malicious formula string must be OWASP-escaped with leading single quote
    notes = {cid: row[5] for cid, row in by_cid.items()}
    for cid, payload in zip(("c1", "c2", "c3", "c4"), _MALICIOUS_FORMULAS, strict=True):
        assert notes[cid] == f"'{payload}"

    lineage_path = pq_path.with_name(f"{pq_path.name}.lineage.json")
    assert lineage_path.is_file()
    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    assert lineage["export_type"] == "golden_records"
    assert lineage["conflict_audit_enabled"] is True
    assert lineage["golden_clusters_count"] == 4
    assert lineage["conflicted_clusters_count"] == 1
    assert lineage["survivorship_rules"]["default_strategy"] == "medoid"
    assert lineage["survivorship_rules"]["fd_groups"] == [["postcode", "city", "region"]]

    # 2. CSV golden-record export with OWASP formula-injection sanitization verified
    csv_ctx = JobContext(
        "j_gold_csv",
        "export",
        {"export_type": "golden_records", "format": "csv", "destination_path": "golden.csv", "sanitize_formulas": True},
        temp_project_store,
        threading.Event(),
    )
    csv_path = exp.run_export_job(csv_ctx)
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = {r["cluster_id"]: r for r in csv.DictReader(fh)}
    for cid, payload in zip(("c1", "c2", "c3", "c4"), _MALICIOUS_FORMULAS, strict=True):
        assert csv_rows[cid]["note"] == f"'{payload}"


@pytest.mark.integration
def test_golden_records_export_xlsx_guarded_owasp(temp_project_store: ProjectStore) -> None:
    _seed_stack_f_project(temp_project_store)
    xlsx_ctx = JobContext(
        "j_gold_xlsx",
        "export",
        {
            "export_type": "golden_records",
            "format": "xlsx",
            "destination_path": "golden.xlsx",
            "sanitize_formulas": True,
        },
        temp_project_store,
        threading.Event(),
    )
    captured_sql: list[str] = []
    real_ensure = ensure_excel_extension

    def _guarded_excel_export(cur: Any, sql: str, dest: Path, fmt: str, opts: str, store: Any, **kw: Any) -> Path:
        captured_sql.append(sql)
        try:
            real_ensure(cur)
        except Exception:
            dest.parent.mkdir(parents=True, exist_ok=True)
            rows_out = cur.execute(sql).fetchall()
            dest.write_text(json.dumps(rows_out, default=str), encoding="utf-8")
            exp.write_guild_lineage_json(
                dest, store=store, metadata={"export_format": fmt, **(kw.get("lineage_metadata") or {})}
            )
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        rows_out = cur.execute(sql).fetchall()
        dest.write_text(json.dumps(rows_out, default=str), encoding="utf-8")
        exp.write_guild_lineage_json(
            dest, store=store, metadata={"export_format": fmt, **(kw.get("lineage_metadata") or {})}
        )
        return dest

    with patch("fused_engine.export._write_atomic_export", side_effect=_guarded_excel_export):
        xlsx_path = exp.run_export_job(xlsx_ctx)
    assert xlsx_path.is_file()
    assert captured_sql
    assert "CASE WHEN" in captured_sql[0]
    xlsx_rows = json.loads(xlsx_path.read_text(encoding="utf-8"))
    exported_notes = {r[5] for r in xlsx_rows}
    for payload in _MALICIOUS_FORMULAS:
        assert f"'{payload}" in exported_notes
    assert xlsx_path.with_name(f"{xlsx_path.name}.lineage.json").is_file()


@pytest.mark.integration
def test_posterior_mi_m20_export_parquet_csv_and_rubin_pooling(temp_project_store: ProjectStore) -> None:
    _seed_stack_f_project(temp_project_store)

    pq_ctx = JobContext(
        "j_mi_pq",
        "export",
        {
            "export_type": "posterior_mi",
            "format": "parquet",
            "destination_path": "mi_m20.parquet",
            "mi_imputations": 20,
            "sanitize_formulas": True,
        },
        temp_project_store,
        threading.Event(),
    )
    pq_path = exp.execute_clusters_export_job(pq_ctx)
    assert pq_path.is_file()

    check_con = duckdb.connect()
    try:
        pq_cols = {
            str(r[0]).lower()
            for r in check_con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq_path.as_posix()}')").fetchall()
        }
        distinct_m, total_rows = check_con.execute(
            f"SELECT COUNT(DISTINCT imputation_id), COUNT(*) FROM read_parquet('{pq_path.as_posix()}')"
        ).fetchone() or (0, 0)
        sanitized_notes = {
            r[0]
            for r in check_con.execute(f"SELECT DISTINCT note FROM read_parquet('{pq_path.as_posix()}')").fetchall()
        }
    finally:
        check_con.close()

    assert "source_dataset" in pq_cols
    assert distinct_m == 20
    assert total_rows == 20 * 7
    for payload in _MALICIOUS_FORMULAS:
        assert f"'{payload}" in sanitized_notes

    rubin_path = pq_path.with_name(f"{pq_path.name}.rubin_pooled.json")
    assert rubin_path.is_file()
    pooled = json.loads(rubin_path.read_text(encoding="utf-8"))
    assert pooled["m_imputations"] == 20
    for key in ("duplicate_rate", "mean_cluster_size"):
        est = pooled[key]
        assert math.isfinite(est["q_bar"])
        assert math.isfinite(est["t_var"])
        assert est["t_var"] >= est["u_bar"] >= 0.0
        assert math.isfinite(est["se"])
        assert est["se"] >= 0.0
    assert pooled["duplicate_rate"]["q_bar"] > 0.0
    assert pooled["mean_cluster_size"]["q_bar"] > 1.0

    lineage = json.loads(pq_path.with_name(f"{pq_path.name}.lineage.json").read_text(encoding="utf-8"))
    assert lineage["export_type"] == "posterior_mi"
    assert lineage["mi_imputations"] == 20
    assert lineage["rubin_pooled_estimates"]["m_imputations"] == 20
    assert lineage["survivorship_rules"] is not None

    # CSV export of M=20 MI datasets
    csv_ctx = JobContext(
        "j_mi_csv",
        "export",
        {"export_type": "posterior_mi", "format": "csv", "destination_path": "mi_m20.csv", "mi_imputations": 20},
        temp_project_store,
        threading.Event(),
    )
    csv_path = exp.run_export_job(csv_ctx)
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 20 * 7
    assert len({r["imputation_id"] for r in rows}) == 20
    assert all(r.get("source_dataset") in {"registry", "crm", "legacy"} for r in rows)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_survivorship_api_roundtrip_and_export_route_dispatch(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    _seed_stack_f_project(temp_project_store)

    r_get = await client.get("/api/v1/outputs/survivorship")
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["config"]["enabled"] is True
    assert body["config"]["fd_groups"] == [["postcode", "city", "region"]]
    assert "postcode" in body["available_columns"]
    assert "registry" in body["available_sources"]
    assert len(body["preview"]) >= 1
    assert body["preview"][0]["cluster_id"] == "c1"
    assert body["preview"][0]["golden_record"]["region"] == "NY"
    assert body["preview"][0]["conflict_count"] >= 1

    r_put = await client.put(
        "/api/v1/outputs/survivorship",
        json={
            "enabled": True,
            "default_strategy": "source_priority",
            "source_priority": ["crm", "registry", "legacy"],
            "column_strategies": {"city": "most_complete"},
            "fd_groups": [],
            "conflict_audit": False,
        },
    )
    assert r_put.status_code == 200
    updated = r_put.json()
    assert updated["config"]["default_strategy"] == "source_priority"
    assert updated["config"]["conflict_audit"] is False
    assert updated["preview"][0]["golden_record"]["city"] == "Brooklyn"

    # Verify export endpoint accepts golden_records and posterior_mi
    with patch("fused_engine.api.routers.outputs_export.job_manager.submit_job", return_value="j_stack_f") as mock_sub:
        r_exp1 = await client.post(
            "/api/v1/outputs/export",
            json={"export_type": "golden_records", "format": "parquet", "destination_path": "g.parquet"},
        )
        r_exp2 = await client.post(
            "/api/v1/outputs/export",
            json={"export_type": "posterior_mi", "format": "csv", "destination_path": "mi.csv", "mi_imputations": 20},
        )
    assert r_exp1.status_code == 202
    assert r_exp2.status_code == 202
    assert mock_sub.call_count == 2


@pytest.mark.integration
@pytest.mark.asyncio
async def test_two_column_clusters_enriched_from_norm_and_src_tables(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify real 2-column (cluster_id, unique_id) clusters with source:uid prefixes enrich from norm_*/src_* tables."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE norm_registry (record_id VARCHAR, full_name VARCHAR, city VARCHAR, note VARCHAR)"
    )
    con.executemany(
        "INSERT INTO norm_registry VALUES (?, ?, ?, ?)",
        [("r1", "Alice A. Smith", "Manila", "=CMD|' /C calc'!A0"), ("r2", "Bob Jones", "Cebu", "ok")],
    )
    con.execute("CREATE OR REPLACE TABLE src_crm (unique_id VARCHAR, full_name VARCHAR, city VARCHAR, note VARCHAR)")
    con.executemany(
        "INSERT INTO src_crm VALUES (?, ?, ?, ?)",
        [("c1", "Alice Smith", "Quezon City", "crm_note"), ("c2", "Robert Jones", "Cebu", "+1+1")],
    )
    con.execute("CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
    con.executemany(
        "INSERT INTO clusters VALUES (?, ?)",
        [("cl_1", "registry:r1"), ("cl_1", "crm:c1"), ("cl_2", "registry:r2"), ("cl_2", "crm:c2")],
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)",
        [("r1", "c1", "registry", "crm", 0.85), ("r2", "c2", "registry", "crm", 0.70)],
    )

    surv = SurvivorshipConfig(
        enabled=True,
        default_strategy="source_priority",
        source_priority=["registry", "crm"],
        column_strategies={"city": "source_priority"},
        fd_groups=[],
        conflict_audit=True,
    )
    cfg = temp_project_store.read_config()
    cfg["link_mode"] = "link_only"
    cfg["sources"] = [{"name": "registry", "unique_id_col": "record_id"}, {"name": "crm", "unique_id_col": "unique_id"}]
    cfg["survivorship"] = surv.model_dump(mode="json")
    temp_project_store.write_config(cfg)

    r_get = await client.get("/api/v1/outputs/survivorship")
    assert r_get.status_code == 200
    body = r_get.json()
    assert set(body["available_columns"]) == {"full_name", "city", "note"}
    assert set(body["available_sources"]) == {"registry", "crm"}
    assert len(body["preview"]) == 2
    p0 = next(item for item in body["preview"] if item["cluster_id"] == "cl_1")
    assert p0["golden_record"] == {"full_name": "Alice A. Smith", "city": "Manila", "note": "=CMD|' /C calc'!A0"}
    assert p0["conflict_count"] == 3

    gold_path = exp.execute_clusters_export_job(
        JobContext(
            "j_2col_g",
            "export",
            {
                "export_type": "golden_records",
                "format": "parquet",
                "destination_path": "two_col_golden.parquet",
                "sanitize_formulas": True,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    mi_path = exp.execute_clusters_export_job(
        JobContext(
            "j_2col_mi",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "two_col_mi.parquet",
                "mi_imputations": 20,
                "sanitize_formulas": True,
            },
            temp_project_store,
            threading.Event(),
        )
    )

    chk = duckdb.connect()
    try:
        g_rows = {
            r[0]: r
            for r in chk.execute(
                f"SELECT cluster_id, full_name, city, note, conflict_count FROM read_parquet('{gold_path.as_posix()}')"
            ).fetchall()
        }
        mi_cols = {
            str(r[0]).lower()
            for r in chk.execute(f"DESCRIBE SELECT * FROM read_parquet('{mi_path.as_posix()}')").fetchall()
        }
        mi_cnt, mi_m = chk.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT imputation_id) FROM read_parquet('{mi_path.as_posix()}')"
        ).fetchone() or (0, 0)
        mi_cities = {
            r[0] for r in chk.execute(f"SELECT DISTINCT city FROM read_parquet('{mi_path.as_posix()}')").fetchall()
        }
    finally:
        chk.close()

    assert g_rows["cl_1"] == ("cl_1", "Alice A. Smith", "Manila", "'=CMD|' /C calc'!A0", 3)
    assert g_rows["cl_2"] == ("cl_2", "Bob Jones", "Cebu", "ok", 2)
    assert {"imputation_id", "cluster_id", "unique_id", "source_dataset", "full_name", "city", "note"} <= mi_cols
    assert mi_cnt == 20 * 4
    assert mi_m == 20
    assert mi_cities == {"Manila", "Quezon City", "Cebu"}

    pooled = json.loads(mi_path.with_name(f"{mi_path.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled["duplicate_rate"]["q_bar"] > 0.0
    assert pooled["mean_cluster_size"]["q_bar"] > 1.0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dedupe_only_multisource_incremental_enrichment_golden_and_mi(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-117: dedupe_only with 2+ sources (incl. incremental delta) enriches 100% of attributes in preview, Golden Records, and Posterior MI."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE TABLE src_base (unique_id VARCHAR, full_name VARCHAR, city VARCHAR)")
    con.executemany(
        "INSERT INTO src_base VALUES (?, ?, ?)", [("u1", "Alice Base", "Manila"), ("u2", "Bob Base", "Cebu")]
    )
    con.execute("CREATE OR REPLACE TABLE src_delta (unique_id VARCHAR, full_name VARCHAR, city VARCHAR)")
    con.executemany("INSERT INTO src_delta VALUES (?, ?, ?)", [("d1", "Alice Delta", "Makati")])
    con.execute("CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
    con.executemany("INSERT INTO clusters VALUES (?, ?)", [("c1", "u1"), ("c1", "d1"), ("c2", "u2")])
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)"
    )
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?)", [("u1", "d1", 0.9)])

    surv = SurvivorshipConfig(
        enabled=True, default_strategy="source_priority", source_priority=["base", "delta"], conflict_audit=True
    )
    cfg = temp_project_store.read_config()
    cfg["link_mode"] = "dedupe_only"
    cfg["sources"] = [{"name": "base"}, {"name": "delta"}]
    cfg["survivorship"] = surv.model_dump(mode="json")
    temp_project_store.write_config(cfg)

    r_get = await client.get("/api/v1/outputs/survivorship")
    assert r_get.status_code == 200
    body = r_get.json()
    assert set(body["available_columns"]) == {"full_name", "city"}
    by_cid = {item["cluster_id"]: item["golden_record"] for item in body["preview"]}
    assert by_cid["c1"] == {"full_name": "Alice Base", "city": "Manila"}
    assert by_cid["c2"] == {"full_name": "Bob Base", "city": "Cebu"}

    g_path = exp.execute_clusters_export_job(
        JobContext(
            "j_f117_g",
            "export",
            {"export_type": "golden_records", "format": "parquet", "destination_path": "f117_g.parquet"},
            temp_project_store,
            threading.Event(),
        )
    )
    mi_path = exp.execute_clusters_export_job(
        JobContext(
            "j_f117_mi",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "f117_mi.parquet",
                "mi_imputations": 5,
            },
            temp_project_store,
            threading.Event(),
        )
    )

    chk = duckdb.connect()
    try:
        g_rows = {
            r[0]: r[1:]
            for r in chk.execute(
                f"SELECT cluster_id, full_name, city, conflict_count FROM read_parquet('{g_path.as_posix()}')"
            ).fetchall()
        }
        mi_cities = {
            r[0] for r in chk.execute(f"SELECT DISTINCT city FROM read_parquet('{mi_path.as_posix()}')").fetchall()
        }
        mi_nulls = chk.execute(
            f"SELECT COUNT(*) FROM read_parquet('{mi_path.as_posix()}') WHERE full_name IS NULL OR city IS NULL"
        ).fetchone()
    finally:
        chk.close()

    assert g_rows == {"c1": ("Alice Base", "Manila", 2), "c2": ("Bob Base", "Cebu", 0)}
    assert mi_cities == {"Manila", "Makati", "Cebu"}
    assert mi_nulls == (0,)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_custom_unique_id_col_enrichment_golden_and_mi(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-124: custom unique_id_col (customer_id) enriches 100% of attributes and never leaks PK into survivorship columns."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE TABLE src_crm (customer_id VARCHAR, full_name VARCHAR, city VARCHAR)")
    con.executemany(
        "INSERT INTO src_crm VALUES (?, ?, ?)",
        [("k1", "Alice A. Smith", "Manila"), ("k2", "Alice Smith", "Cebu"), ("k3", "Bob Jones", "Davao")],
    )
    con.execute("CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, customer_id VARCHAR)")
    con.executemany("INSERT INTO clusters VALUES (?, ?)", [("cl1", "k1"), ("cl1", "k2"), ("cl2", "k3")])
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (customer_id_l VARCHAR, customer_id_r VARCHAR, match_probability DOUBLE)"
    )
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?)", [("k1", "k2", 0.95)])

    surv = SurvivorshipConfig(enabled=True, default_strategy="most_complete", conflict_audit=True)
    cfg = temp_project_store.read_config()
    cfg["link_mode"] = "dedupe_only"
    cfg["unique_id_column_name"] = "customer_id"
    cfg["sources"] = [{"name": "crm", "unique_id_col": "customer_id"}]
    cfg["survivorship"] = surv.model_dump(mode="json")
    temp_project_store.write_config(cfg)

    r_get = await client.get("/api/v1/outputs/survivorship")
    assert r_get.status_code == 200
    body = r_get.json()
    assert set(body["available_columns"]) == {"full_name", "city"}
    assert "customer_id" not in body["available_columns"]
    p0 = next(item for item in body["preview"] if item["cluster_id"] == "cl1")
    assert p0["golden_record"] == {"full_name": "Alice A. Smith", "city": "Manila"}

    g_path = exp.execute_clusters_export_job(
        JobContext(
            "j_f124_g",
            "export",
            {"export_type": "golden_records", "format": "parquet", "destination_path": "f124_g.parquet"},
            temp_project_store,
            threading.Event(),
        )
    )
    mi_path = exp.execute_clusters_export_job(
        JobContext(
            "j_f124_mi",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "f124_mi.parquet",
                "mi_imputations": 5,
            },
            temp_project_store,
            threading.Event(),
        )
    )

    chk = duckdb.connect()
    try:
        g_cols = [
            str(r[0]).lower()
            for r in chk.execute(f"DESCRIBE SELECT * FROM read_parquet('{g_path.as_posix()}')").fetchall()
        ]
        g_rows = {
            r[0]: r[1:]
            for r in chk.execute(
                f"SELECT cluster_id, full_name, city FROM read_parquet('{g_path.as_posix()}')"
            ).fetchall()
        }
        mi_cols = [
            str(r[0]).lower()
            for r in chk.execute(f"DESCRIBE SELECT * FROM read_parquet('{mi_path.as_posix()}')").fetchall()
        ]
        mi_cities = {
            r[0] for r in chk.execute(f"SELECT DISTINCT city FROM read_parquet('{mi_path.as_posix()}')").fetchall()
        }
    finally:
        chk.close()

    assert "customer_id" not in g_cols
    assert g_rows == {"cl1": ("Alice A. Smith", "Manila"), "cl2": ("Bob Jones", "Davao")}
    assert "customer_id" not in mi_cols
    assert {"imputation_id", "cluster_id", "unique_id", "source_dataset", "full_name", "city"} <= set(mi_cols)
    assert mi_cities == {"Manila", "Cebu", "Davao"}
