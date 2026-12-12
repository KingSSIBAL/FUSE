"""Clustering, Hairball Gate, Touched-Subgraph Incremental Match, Bridges, Export & UK RAP Package Tests."""

from __future__ import annotations

import json
import threading
import zipfile
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree as ET

import duckdb
import pyarrow.parquet as pq
import pytest
from fastapi import status

from fused_engine import sqlutil as su
from fused_engine.api.routers.outputs import (
    get_cluster_detail,
    get_model_package,
    list_bridge_items,
    list_clusters,
    resolve_bridge,
)
from fused_engine.cluster import incremental as inc_mod
from fused_engine.cluster import runner as cl_runner
from fused_engine.cluster.runner import (
    cluster_predictions,
    compute_cluster_graph_metrics,
    match_incremental_subgraph,
    persist_clusters,
    run_cluster_job,
)
from fused_engine.export import (
    EXCEL_MAX_DATA_ROWS,
    export_to_csv,
    export_to_excel,
    export_to_parquet,
    run_export_job,
    write_guild_lineage_json,
)
from fused_engine.jobs.context import JobContext
from fused_engine.schemas import BridgeResolveRequest
from fused_engine.splink_layer.cluster import compute_splink_graph_metrics
from fused_engine.storage.models import ModelVersion
from fused_engine.storage.store import ProjectStore

from .conftest import run_job_sync, wait_for_job_async

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient


def test_active_node_clustering_1to1_ties_and_cluster_job(temp_project_store: ProjectStore) -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE input_nodes (unique_id BIGINT, name VARCHAR); "
        "INSERT INTO input_nodes VALUES (1,'A1'),(2,'A2'),(3,'A3'),(10,'B1'),(11,'B2'),(99,'S99'),(100,'S100'); "
        "CREATE TABLE scored_edges (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_edges VALUES (1,2,5.0,0.97),(2,3,4.0,0.94),(10,11,6.0,0.98),(1,99,-5.0,0.03)"
    )
    s = cluster_predictions(
        con=con,
        scored_table="scored_edges",
        threshold_match_weight=0.0,
        output_table="clusters_cc",
        method="connected_components",
        input_tables=["input_nodes"],
    )
    assert (s.total_records, s.total_clusters, s.singletons, s.multi_record_clusters, s.max_cluster_size) == (
        7,
        4,
        2,
        2,
        3,
    )
    cmap = dict(con.execute("SELECT CAST(unique_id AS INT), CAST(cluster_id AS VARCHAR) FROM clusters_cc").fetchall())
    assert cmap[1] == cmap[2] == cmap[3]
    assert cmap[10] == cmap[11]
    assert len(set(cmap.values())) == 4

    con.execute(
        "CREATE TABLE nodes_1to1 (unique_id BIGINT); INSERT INTO nodes_1to1 VALUES (1),(2),(3),(4); CREATE TABLE edges_1to1 (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); INSERT INTO edges_1to1 VALUES (1,2,5.0),(1,3,5.0),(2,3,1.0)"
    )
    s_low = cluster_predictions(
        con=con,
        scored_table="edges_1to1",
        threshold_match_weight=0.0,
        output_table="c_low",
        single_best_links=True,
        input_tables=["nodes_1to1"],
        ties_method="lowest_id",
    )
    s_drop = cluster_predictions(
        con=con,
        scored_table="edges_1to1",
        threshold_match_weight=0.0,
        output_table="c_drop",
        single_best_links=True,
        input_tables=["nodes_1to1"],
        ties_method="drop",
    )
    assert (s_low.total_records, s_low.max_cluster_size, s_drop.total_records) == (4, 2, 4)

    sc = temp_project_store.get_duckdb_connection()
    sc.execute(
        "CREATE TABLE norm_people (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_people VALUES (1,'Smith'),(2,'Smith'),(3,'Jones'); CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE, match_probability DOUBLE); INSERT INTO scored_pairs VALUES (1,2,4.5,0.95)"
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={"link_type": "dedupe_only"}
            )
        )
        sess.commit()
    run_job_sync(
        temp_project_store,
        "cluster",
        {"model_version": "v1", "threshold_match_weight": 0.0},
        run_cluster_job,
        job_id="job_clust_1",
    )
    assert pq.read_metadata(temp_project_store.project_dir / "cache" / "clusters_v1.parquet").num_rows == 3


def test_igraph_metrics_and_hairball_gate(temp_project_store: ProjectStore) -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE dc (unique_id INT, cluster_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO dc VALUES (1,'c1','ds'),(2,'c1','ds'),(3,'c1','ds'),(4,'c1','ds'),(5,'c1','ds'),(6,'c1','ds'); "
        "CREATE TABLE de (unique_id_l INT, unique_id_r INT, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO de VALUES (1,2,'ds','ds',5.0,0.97),(2,3,'ds','ds',5.0,0.97),(1,3,'ds','ds',5.0,0.97),(3,4,'ds','ds',1.5,0.75),(4,5,'ds','ds',5.0,0.97),(5,6,'ds','ds',5.0,0.97),(4,6,'ds','ds',5.0,0.97)"
    )
    cent, bridges, dens = compute_splink_graph_metrics(con=con, clusters_table="dc", edges_table="de")
    assert 0.0 < dens["c1"] < 1.0
    assert len(bridges) == 1
    assert len(cent) == 6

    pcon = temp_project_store.get_duckdb_connection()
    pcon.execute(
        "CREATE OR REPLACE TABLE clusters AS SELECT i AS unique_id, CASE WHEN i <= 505 THEN 'hairball_cluster' ELSE 'small_cluster' END AS cluster_id FROM range(1, 516) t(i); "
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES (506, 507, 4.0, 0.94), (508, 509, -4.5, 0.04)"
    )
    by_id = {c["cluster_id"]: c for c in list_clusters(limit=100, store=temp_project_store)}
    assert by_id["hairball_cluster"]["size"] == 505
    assert by_id["hairball_cluster"]["is_oversized_hairball"] is True
    assert by_id["small_cluster"]["size"] == 10
    assert by_id["small_cluster"]["is_oversized_hairball"] is False
    assert by_id["small_cluster"]["density"] == pytest.approx(2.0 / 90.0)
    detail = get_cluster_detail(cluster_id="small_cluster", store=temp_project_store)
    assert {(int(str(e["unique_id_l"])), int(str(e["unique_id_r"]))) for e in detail["edges"]} == {(506, 507)}
    gm = compute_cluster_graph_metrics(
        con=pcon, clusters_table="clusters", scored_dir="scored_pairs", threshold_match_weight=0.0
    )
    assert gm.total_clusters == 2
    assert any(sc.get("is_oversized_hairball") for sc in gm.suspicious_clusters)


@pytest.mark.asyncio
async def test_incremental_subgraph_bridges_and_job(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE clusters (unique_id VARCHAR, cluster_id VARCHAR); INSERT INTO clusters VALUES ('1','c_alpha'),('2','c_alpha'),('10','c_beta'),('11','c_beta'),('99','c_untouched')"
    )
    deltas = [
        {"unique_id": "200", "candidate_links": [{"target_uid": "1", "match_weight": -3.0}]},
        {"unique_id": "201", "candidate_links": [{"target_uid": "1", "match_weight": 4.5}]},
        {
            "unique_id": "202",
            "source_dataset": "delta_batch",
            "candidate_links": [{"target_uid": "2", "match_weight": 5.0}, {"target_uid": "10", "match_weight": 3.5}],
        },
    ]
    res = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=deltas,
        clusters_table="clusters",
        threshold_weight=0.0,
        model_version="v1",
    )
    assert res["touched_clusters"] == ["c_alpha", "c_beta"]
    assert res["bridges_queued"][0]["uid"] == "202"
    assert con.execute("SELECT cluster_id FROM clusters WHERE unique_id = '99'").fetchone() == ("c_untouched",)
    bridges = list_bridge_items(store=temp_project_store)
    assert len(bridges) == 1
    assert set(bridges[0].candidate_cluster_ids) == {"c_alpha", "c_beta"}
    assert (
        resolve_bridge(
            bridge_id=bridges[0].id,
            req=BridgeResolveRequest(action="attach", target_cluster_id="c_alpha"),
            store=temp_project_store,
        ).status
        == "resolved"
    )
    assert list_bridge_items(store=temp_project_store) == []
    assert {"1", "2", "201", "202"}.issubset(
        {str(r["unique_id"]) for r in get_cluster_detail(cluster_id="c_alpha", store=temp_project_store)["records"]}
    )

    con.execute(
        "CREATE OR REPLACE TABLE src_inc_job_test (unique_id VARCHAR, name VARCHAR); INSERT INTO src_inc_job_test VALUES ('101','Alice'),('102','Bob')"
    )
    resp = await client.post("/api/v1/outputs/incremental", json={"source_name": "inc_job_test"})
    assert resp.status_code == status.HTTP_202_ACCEPTED
    done_job = await wait_for_job_async(temp_project_store, resp.json()["job_id"])
    assert done_job.status == "done"
    assert (done_job.params_json or {}).get("new_records_ingested") == 2


@pytest.mark.asyncio
async def test_streaming_export_formats_sanitization_where_guard_and_uk_rap_package(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE export_clusters (unique_id INT, cluster_id VARCHAR, full_name VARCHAR); INSERT INTO export_clusters VALUES (1,'c1','Alice Smith'),(2,'c1','=SUM(1,2)'),(3,'c2','+cmd|''/C calc''!A0')"
    )
    out_xlsx = export_to_excel(
        destination_path=tmp_path / "guild.xlsx", store=temp_project_store, table_name="export_clusters"
    )
    with zipfile.ZipFile(out_xlsx, "r") as zf:
        sheets = [
            el.attrib.get("name")
            for el in ET.fromstring(zf.read("xl/workbook.xml")).findall(
                ".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheet"
            )
        ]
        assert "Clusters" in sheets
    lineage = json.loads(write_guild_lineage_json(out_xlsx, store=temp_project_store).read_text(encoding="utf-8"))
    assert "exported_at" in lineage

    single_xlsx = tmp_path / "single.xlsx"
    export_to_excel(
        destination_path=single_xlsx, con=con, table_name="export_clusters", sheet_name="Export", sanitize_formulas=True
    )
    names = [
        str(r[0])
        for r in con.execute(
            f"SELECT full_name FROM read_xlsx('{single_xlsx.as_posix()}') ORDER BY unique_id"
        ).fetchall()
    ]
    assert names[0] == "Alice Smith"
    assert names[1].startswith("'=SUM")

    pq_out = export_to_parquet(
        destination_path=tmp_path / "clusters_out.parquet", store=temp_project_store, table_name="export_clusters"
    )
    assert pq.read_metadata(pq_out).num_rows == 3
    assert "ZSTD" in str(pq.read_metadata(pq_out).row_group(0).column(0).compression).upper()

    assert EXCEL_MAX_DATA_ROWS == 1_048_575
    con.execute("CREATE VIEW over_limit AS SELECT range AS id FROM range(0, 1048576)")
    with pytest.raises(ValueError, match="1,048,575"):
        export_to_excel(destination_path=tmp_path / "big.xlsx", con=con, table_name="over_limit", sheet_name="Export")

    con.execute(
        "CREATE OR REPLACE TABLE clusters (unique_id INT, cluster_id VARCHAR, note VARCHAR); INSERT INTO clusters VALUES (1,'c1','=1+1'),(2,'c1','normal_note')"
    )
    r_bad = await client.post(
        "/api/v1/outputs/export",
        json={
            "export_type": "clusters",
            "format": "csv",
            "destination_path": str(tmp_path / "bad.csv"),
            "where_clause": "1=1; DROP TABLE clusters",
        },
    )
    assert r_bad.status_code == status.HTTP_403_FORBIDDEN

    csv_dest = temp_project_store.project_dir / "exports" / "clean_clusters.csv"
    r_ok = await client.post(
        "/api/v1/outputs/export",
        json={"export_type": "clusters", "format": "csv", "destination_path": str(csv_dest), "sanitize_formulas": True},
    )
    assert r_ok.status_code == status.HTTP_202_ACCEPTED
    await wait_for_job_async(temp_project_store, r_ok.json()["job_id"])
    assert "'=1+1" in csv_dest.read_text(encoding="utf-8")

    pkg = get_model_package(model_version="v1", store=temp_project_store)
    r_pkg = await client.get("/api/v1/outputs/model-package?model_version=v1")
    assert r_pkg.status_code == 200
    assert len(pkg.settings_hash16) == 16
    assert pkg.splink_version
    assert pkg.duckdb_version


def test_auto_tune_probe_tables_cleanup_on_exception(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CLU-01: Ensure probe tables are dropped even if an exception occurs during tuning
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE)")
    con.execute("INSERT INTO scored_pairs VALUES (1, 2, 4.0)")
    con.execute(
        "CREATE TABLE norm_src (unique_id INT, cluster VARCHAR); INSERT INTO norm_src VALUES (1, 'c1'), (2, 'c1')"
    )

    ctx = JobContext(
        job_id="test_tune_job", kind="cluster", params={}, store=temp_project_store, cancel_flag=threading.Event()
    )

    def _boom(*args: Any, **kwargs: Any) -> Any:
        con.execute("CREATE TABLE IF NOT EXISTS _fused_cluster_probe (cluster_id VARCHAR, unique_id VARCHAR)")
        raise RuntimeError("Simulated failure during clustering probe")

    monkeypatch.setattr(cl_runner, "cluster_predictions", _boom)

    _th, _summ = cl_runner._auto_tune_cluster_threshold(
        con=con,
        ctx=ctx,
        scored_input=None,
        threshold=0.0,
        method="connected_components",
        ties_method="lowest_id",
        input_tables_list=["norm_src"],
        is_link_only=False,
    )
    assert su.table_exists(con, "_fused_cluster_probe") is False
    assert su.table_exists(con, "_fused_scored_eval") is False


def test_persist_clusters_version_variant_matching(temp_project_store: ProjectStore) -> None:
    # CLU-02: Ensure persist_clusters finds ModelVersion if version string formatting varies (e.g. 'v1' vs 'v0001')
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}, metrics_json={})
        )
        sess.commit()

    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', '1')"
    )

    # Persist with 'v0001', which should match 'v1'
    persist_clusters(
        store=temp_project_store, model_version="v0001", clusters_table="clusters", con=con, threshold_weight=1.5
    )

    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.threshold_weight == 1.5
        assert "cluster_metrics" in (mv.metrics_json or {})


def test_match_incremental_subgraph_no_caller_dict_mutation(temp_project_store: ProjectStore) -> None:
    # INC-01: Ensure match_incremental_subgraph does not mutate caller record dicts in place
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE clusters (unique_id VARCHAR, cluster_id VARCHAR)")
    con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")

    raw_record = {"name": "Alice", "city": "London"}
    records_input = [raw_record]

    res = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=records_input,
        clusters_table="clusters",
        existing_edges_table="scored_pairs",
        persist=False,
    )
    assert len(res["assigned"]) == 1
    # Caller record must NOT have unique_id injected
    assert "unique_id" not in raw_record
    assert "id" not in raw_record
    assert raw_record == {"name": "Alice", "city": "London"}


def test_persist_bridge_resolutions_raises_on_error() -> None:
    # INC-02: Ensure _persist_bridge_resolutions propagates SQLite errors instead of swallowing them
    from unittest.mock import MagicMock

    mock_store = MagicMock()
    mock_store.uow.side_effect = RuntimeError("Database locked")

    bridges = [{"uid": "u1", "src": "delta", "candidate_cluster_ids": ["c1", "c2"]}]
    with pytest.raises(RuntimeError, match="Database locked"):
        inc_mod._persist_bridge_resolutions(mock_store, bridges, record_count=1)


def test_export_case_insensitive_numeric_cols_labels_schema_and_job_paths(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify case-insensitive numeric export preservation, canonical labels_current materialization, SQLite error propagation, and run_export_job paths."""
    from fused_engine.export import _LABELS_COLS, _materialize_sqlite_labels_temp
    from fused_engine.storage.models import Label, LabelSet

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE scored_v0001 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, full_name VARCHAR); "
        "INSERT INTO scored_v0001 VALUES ('1', '2', -2.5, '=SUM(1,2)'), ('3', '4', 4.0, 'Bob'); "
        "CREATE OR REPLACE TABLE model_config (key VARCHAR, value VARCHAR); "
        "INSERT INTO model_config VALUES ('link_type', 'dedupe_only');"
    )

    # Case-insensitive columns=['MATCH_WEIGHT', 'FULL_NAME'] with sanitize_formulas=True preserves DOUBLE -2.5
    ci_pq = export_to_parquet(
        destination_path=tmp_path / "ci_pairs.parquet",
        store=temp_project_store,
        con=con,
        table_name="scored_v0001",
        columns=["MATCH_WEIGHT", "FULL_NAME"],
        sanitize_formulas=True,
    )
    ci_tbl = pq.read_table(ci_pq)
    assert ci_tbl.column_names == ["match_weight", "full_name"]
    assert ci_tbl["match_weight"].to_pylist() == [-2.5, 4.0]
    assert ci_tbl["full_name"].to_pylist() == ["'=SUM(1,2)", "Bob"]

    # Empty labels_current vs populated labels_current yield identical 14-column canonical schema
    empty_lbl_pq = run_export_job(
        JobContext(
            "exp_lbl_empty",
            "export",
            {"export_type": "labels", "format": "parquet", "destination_path": str(tmp_path / "labels_empty.parquet")},
            temp_project_store,
            threading.Event(),
        )
    )
    empty_tbl = pq.read_table(empty_lbl_pq)
    assert tuple(empty_tbl.column_names) == _LABELS_COLS
    assert empty_tbl.num_rows == 0

    with temp_project_store.uow() as sess:
        sess.add(LabelSet(id="ls_exp", name="ExportSet", kind="manual"))
        sess.flush()
        sess.add(
            Label(
                id="lbl_1",
                label_set_id="ls_exp",
                uid_l="1",
                src_l="src_a",
                uid_r="2",
                src_r="src_a",
                clerical_match_score=1.0,
                reviewer="alice",
                queue_source="manual",
                scores_visible=True,
                note="=1+1",
            )
        )
    lbl_csv = run_export_job(
        JobContext(
            "exp_lbl_csv",
            "export",
            {"export_type": "labels", "format": "csv", "destination_path": str(tmp_path / "labels.csv")},
            temp_project_store,
            threading.Event(),
        )
    )
    assert lbl_csv.is_file()
    assert "'=1+1" in lbl_csv.read_text(encoding="utf-8")
    lbl_pq = run_export_job(
        JobContext(
            "exp_lbl_pq",
            "export",
            {"export_type": "labels", "format": "parquet", "destination_path": str(tmp_path / "labels.parquet")},
            temp_project_store,
            threading.Event(),
        )
    )
    pop_tbl = pq.read_table(lbl_pq)
    assert tuple(pop_tbl.column_names) == _LABELS_COLS
    assert pop_tbl.num_rows == 1
    assert "uid_l" not in pop_tbl.column_names

    # SQLite error in _materialize_sqlite_labels_temp must propagate, not swallow into 0 rows
    with monkeypatch.context() as mp:
        mp.setattr(temp_project_store, "get_sqlite_session", lambda: (_ for _ in ()).throw(RuntimeError("sqlite down")))
        with pytest.raises(RuntimeError, match="sqlite down"):
            _materialize_sqlite_labels_temp(con, temp_project_store)

    # run_export_job pairs (.parquet + .xlsx with column projection), model_config, and error handling
    pairs_pq = run_export_job(
        JobContext(
            "exp_pairs_pq",
            "export",
            {
                "export_type": "pairs",
                "model_version": "v0001",
                "format": "parquet",
                "columns": ["MATCH_WEIGHT"],
                "destination_path": str(tmp_path / "pairs.parquet"),
            },
            temp_project_store,
            threading.Event(),
        )
    )
    assert pq.read_table(pairs_pq)["match_weight"].to_pylist() == [-2.5, 4.0]

    pairs_xlsx = run_export_job(
        JobContext(
            "exp_pairs_xlsx",
            "export",
            {
                "export_type": "pairs",
                "model_version": "v0001",
                "format": "xlsx",
                "columns": ["MATCH_WEIGHT", "FULL_NAME"],
                "destination_path": str(tmp_path / "pairs.xlsx"),
            },
            temp_project_store,
            threading.Event(),
        )
    )
    xlsx_rows = con.execute(
        f"SELECT match_weight, full_name FROM read_xlsx('{pairs_xlsx.as_posix()}') ORDER BY match_weight"
    ).fetchall()
    assert xlsx_rows == [(-2.5, "'=SUM(1,2)"), (4.0, "Bob")]

    cfg_pq = run_export_job(
        JobContext(
            "exp_cfg",
            "export",
            {
                "export_type": "model_config",
                "format": "parquet",
                "destination_path": str(tmp_path / "model_config.parquet"),
            },
            temp_project_store,
            threading.Event(),
        )
    )
    assert pq.read_table(cfg_pq).to_pydict() == {"key": ["link_type"], "value": ["dedupe_only"]}

    with pytest.raises(KeyError):
        run_export_job(
            JobContext("exp_missing_dest", "export", {"export_type": "pairs"}, temp_project_store, threading.Event())
        )
    with pytest.raises(ValueError, match="Unsupported export format"):
        run_export_job(
            JobContext(
                "exp_bad_fmt",
                "export",
                {"export_type": "pairs", "format": "xml", "destination_path": str(tmp_path / "bad.xml")},
                temp_project_store,
                threading.Event(),
            )
        )
    assert export_to_csv(
        tmp_path / "pairs_san.csv",
        store=temp_project_store,
        con=con,
        table_name="scored_v0001",
        columns=["MATCH_WEIGHT", "FULL_NAME"],
    ).is_file()

    # Non-scalar VARCHAR[] and STRUCT(... VARCHAR) columns must bypass formula sanitization without BinderException
    con.execute(
        "CREATE OR REPLACE TABLE nested_str_tbl AS SELECT '=1+1'::VARCHAR AS scalar_s, ['=x', 'y']::VARCHAR[] AS arr_s, {'v': '=z'}::STRUCT(v VARCHAR) AS struct_s"
    )
    nested_csv = export_to_csv(tmp_path / "nested.csv", store=temp_project_store, con=con, table_name="nested_str_tbl")
    assert nested_csv.is_file()
    nested_pq = export_to_parquet(
        tmp_path / "nested.parquet",
        store=temp_project_store,
        con=con,
        table_name="nested_str_tbl",
        sanitize_formulas=True,
    )
    assert pq.read_table(nested_pq).to_pydict() == {
        "scalar_s": ["'=1+1"],
        "arr_s": [["=x", "y"]],
        "struct_s": [{"v": "=z"}],
    }


def test_incremental_custom_uid_and_non_unique_id_scored_edges(temp_project_store: ProjectStore) -> None:
    """Verify incremental matching honors configured custom UIDs, resolves __row-prefixed tables, and reuses id_l/id_r and <uid>_l/<uid>_r scored edges."""
    assert inc_mod._extract_uid({"cust_uid": "c1", "id": "fallback"}, ("cust_uid",)) == "c1"
    assert inc_mod._extract_uid({"unique_id": "u1", "id": "i1"}) == "u1"

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE src_cust (__row BIGINT, cust_uid VARCHAR, first_name VARCHAR); "
        "INSERT INTO src_cust VALUES (1, 'c1', 'Alice'); "
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters VALUES ('cl_1', 'c1'), ('cl_2', 'c2'); "
        "CREATE OR REPLACE TABLE scored_id (id_l VARCHAR, id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_id VALUES ('c_new_id', 'c2', 5.0); "
        "CREATE OR REPLACE TABLE scored_cust (cust_uid_l VARCHAR, cust_uid_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_cust VALUES ('c_new_cust', 'c2', 5.0);"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "cust", "unique_id_col": "cust_uid"}]}
    )

    # Reuses existing id_l/id_r scored edges
    res_id = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[{"cust_uid": "c_new_id"}],
        clusters_table="clusters",
        existing_edges_table="scored_id",
        threshold_weight=0.0,
        persist=False,
    )
    assert {a["unique_id"]: a["cluster_id"] for a in res_id["assigned"]}["c_new_id"] == "cl_2"

    # Reuses existing <uid>_l/<uid>_r scored edges and resolves custom UID (not __row) during unscored attribute matching
    res_cust = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[{"cust_uid": "c_new_cust"}, {"cust_uid": "c_attr", "first_name": "Alice"}],
        clusters_table="clusters",
        existing_edges_table="scored_cust",
        threshold_weight=0.0,
        persist=False,
    )
    by_uid = {a["unique_id"]: a["cluster_id"] for a in res_cust["assigned"]}
    assert by_uid["c_new_cust"] == "cl_2"
    assert by_uid["c_attr"] == "cl_1"

    # Multi-source id-keyed unscored attribute match preserves qualified a:55 instead of raw id 55
    su.drop_rel(con, "clusters")
    con.execute(
        "DROP TABLE src_cust; "
        "CREATE OR REPLACE TABLE src_a (id BIGINT, first_name VARCHAR); INSERT INTO src_a VALUES (1, 'Alice'); "
        "CREATE OR REPLACE TABLE src_b (id BIGINT, first_name VARCHAR); INSERT INTO src_b VALUES (2, 'Bob'); "
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('cl_b', 'b:2');"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_and_dedupe", "sources": [{"name": "a"}, {"name": "b"}]}
    )
    ms_rec = {"id": 55, "source_dataset": "a", "first_name": "Bob"}
    res_ms = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[ms_rec],
        clusters_table="clusters",
        existing_edges_table="missing_scored_pairs",
        threshold_weight=0.0,
        persist=False,
    )
    assert ms_rec == {"id": 55, "source_dataset": "a", "first_name": "Bob"}
    assert {a["unique_id"]: a["cluster_id"] for a in res_ms["assigned"]}["a:55"] == "cl_b"


def test_incremental_single_source_colon_uid_and_bridge_over_physical_table(temp_project_store: ProjectStore) -> None:
    """Verify single-source colon UIDs stay unprefixed in incremental matching and bridge resolution updates physical clusters_v* tables."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('c_urn1', 'urn:1'), ('c_urn2', 'urn:2');"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "entities"}]}
    )

    res = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {
                "unique_id": "urn:3",
                "candidate_links": [
                    {"target_uid": "urn:1", "match_weight": 5.0},
                    {"target_uid": "urn:2", "match_weight": 4.0},
                ],
            }
        ],
        clusters_table="clusters_v0001",
        existing_edges_table="missing_scored_pairs",
        threshold_weight=0.0,
        model_version="v0001",
    )
    assert res["bridges_queued"][0]["uid"] == "urn:3"
    bridges = list_bridge_items(store=temp_project_store)
    assert len(bridges) == 1

    # Drop view and recreate clusters_v0001 as a physical table to confirm resolve_bridge handles table->view replacement
    su.drop_rel(con, "clusters")
    su.drop_rel(con, "clusters_v0001")
    con.execute(
        "CREATE TABLE clusters_v0001 AS SELECT 'c_urn1' AS cluster_id, 'urn:1' AS unique_id UNION ALL SELECT 'c_urn2', 'urn:2'"
    )

    resolved = resolve_bridge(
        bridge_id=bridges[0].id,
        req=BridgeResolveRequest(action="merge", target_cluster_id="c_urn1"),
        store=temp_project_store,
    )
    assert resolved.status == "resolved"
    cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters_v0001").fetchall())
    assert cmap == {"urn:1": "c_urn1", "urn:2": "c_urn1", "urn:3": "c_urn1"}


def test_incremental_multisource_colon_uids_prefix_and_edges(temp_project_store: ProjectStore) -> None:
    """Verify multisource colon UIDs get <canon_src>: prefix unless already starting with <canon_src>: or (norm_|src_)<canon_src>:."""
    assert inc_mod._qualify_uid("ns:1", "src_a", True) == "a:ns:1"
    assert inc_mod._qualify_uid("a:ns:1", "src_a", True) == "a:ns:1"
    assert inc_mod._qualify_uid("src_a:ns:1", "a", True) == "a:ns:1"
    assert inc_mod._qualify_uid("norm_a:ns:1", "norm_a", True) == "a:ns:1"

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO clusters VALUES ('c_a', 'ns:1', 'src_a'), ('c_b', 'b:ns:1', 'src_b'), ('c_n', 'norm_a:ns:2', 'norm_a'); "
        "CREATE OR REPLACE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_a', 'ns:9', 'src_a', 'ns:1', 6.0), ('src_b', 'ns:9', 'src_b', 'ns:1', 6.0);"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_and_dedupe", "sources": [{"name": "a"}, {"name": "b"}]}
    )

    res = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {"unique_id": "ns:9", "source_dataset": "src_a"},
            {"unique_id": "src_b:ns:9", "source_dataset": "b"},
        ],
        clusters_table="clusters",
        existing_edges_table="scored_pairs",
        threshold_weight=0.0,
        persist=False,
    )
    by_uid = {a["unique_id"]: a["cluster_id"] for a in res["assigned"]}
    assert by_uid["a:ns:9"] == "c_a"
    assert by_uid["b:ns:9"] == "c_b"


def test_second_persisted_incremental_match_against_versioned_clusters(temp_project_store: ProjectStore) -> None:
    """Verify consecutive persisted incremental runs against clusters_v* succeed after clusters_v* becomes a view over 'clusters'."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('c1', '1'), ('c2', '2');"
    )

    res1 = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[{"unique_id": "3", "candidate_links": [{"target_uid": "1", "match_weight": 5.0}]}],
        clusters_table="clusters_v0001",
        existing_edges_table="missing_scored",
        threshold_weight=0.0,
        model_version="v0001",
        persist=True,
    )
    assert {a["unique_id"]: a["cluster_id"] for a in res1["assigned"]} == {"3": "c1"}

    res2 = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {"unique_id": "4", "candidate_links": [{"target_uid": "3", "match_weight": 5.0}]},
            {"unique_id": "5"},
        ],
        clusters_table="clusters_v0001",
        existing_edges_table="missing_scored",
        threshold_weight=0.0,
        model_version="v0001",
        persist=True,
    )
    assert {a["unique_id"]: a["cluster_id"] for a in res2["assigned"]} == {"4": "c1", "5": "5"}
    expected = {"1": "c1", "2": "c2", "3": "c1", "4": "c1", "5": "5"}
    assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters_v0001").fetchall()) == expected
    assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()) == expected
    assert pq.read_metadata(temp_project_store.cache_dir / "clusters_v0001.parquet").num_rows == 5

    # persist=False over a view clusters_v* must expose main-schema _fused_inc_base so a second cursor can read clusters
    res3 = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[{"unique_id": "6", "candidate_links": [{"target_uid": "1", "match_weight": 5.0}]}],
        clusters_table="clusters_v0001",
        existing_edges_table="missing_scored",
        threshold_weight=0.0,
        model_version="v0001",
        persist=False,
    )
    assert {a["unique_id"]: a["cluster_id"] for a in res3["assigned"]} == {"6": "c1"}
    expected_unpersisted = {**expected, "6": "c1"}
    with temp_project_store.get_duckdb_cursor() as read_cur:
        assert dict(read_cur.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()) == expected_unpersisted
        assert (
            dict(read_cur.execute("SELECT unique_id, cluster_id FROM clusters_v0001").fetchall())
            == expected_unpersisted
        )


def test_export_version_padding_and_missing_version_error(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify run_export_job resolves zero-padded version variants and raises when an explicit model_version is missing."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v1 VALUES ('c1', '10'); "
        "CREATE OR REPLACE TABLE clusters AS SELECT cluster_id, unique_id FROM clusters_v1; "
        "CREATE OR REPLACE TABLE scored_v0001 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_v0001 VALUES ('10', '11', 3.5); "
        "CREATE OR REPLACE TABLE scored_pairs AS SELECT * FROM scored_v0001;"
    )

    cl_pq = run_export_job(
        JobContext(
            "exp_cl_v0001",
            "export",
            {
                "export_type": "clusters",
                "model_version": "v0001",
                "format": "parquet",
                "destination_path": str(tmp_path / "cl_v1.parquet"),
            },
            temp_project_store,
            threading.Event(),
        )
    )
    assert pq.read_table(cl_pq).to_pydict() == {"cluster_id": ["c1"], "unique_id": ["10"]}

    sc_pq = run_export_job(
        JobContext(
            "exp_sc_v1",
            "export",
            {
                "export_type": "pairs",
                "model_version": "v1",
                "format": "parquet",
                "destination_path": str(tmp_path / "sc_v1.parquet"),
            },
            temp_project_store,
            threading.Event(),
        )
    )
    assert pq.read_table(sc_pq).to_pydict() == {"unique_id_l": ["10"], "unique_id_r": ["11"], "match_weight": [3.5]}

    with pytest.raises(ValueError, match="v99"):
        run_export_job(
            JobContext(
                "exp_missing_cl",
                "export",
                {
                    "export_type": "clusters",
                    "model_version": "v99",
                    "format": "parquet",
                    "destination_path": str(tmp_path / "miss_cl.parquet"),
                },
                temp_project_store,
                threading.Event(),
            )
        )
    with pytest.raises(ValueError, match="v99"):
        run_export_job(
            JobContext(
                "exp_missing_sc",
                "export",
                {
                    "export_type": "pairs",
                    "model_version": "v99",
                    "format": "parquet",
                    "destination_path": str(tmp_path / "miss_sc.parquet"),
                },
                temp_project_store,
                threading.Event(),
            )
        )


def test_incremental_foreign_pk_attribute_and_single_source_link_only_colon_uid(
    temp_project_store: ProjectStore,
) -> None:
    """Verify per-source UID resolution ignores foreign PK attributes and _detect_multisource handles 1-source link_only / 2-source dedupe_only."""
    # Arrange
    con = temp_project_store.get_duckdb_connection()
    cfg_ms = {
        **temp_project_store.read_config(),
        "link_mode": "link_and_dedupe",
        "sources": [{"name": "a", "unique_id_col": "a_id"}, {"name": "b", "unique_id_col": "b_id"}],
    }
    temp_project_store.write_config(cfg_ms)
    uid_cols, src_uid_map = inc_mod._configured_uid_cols(cfg_ms), inc_mod._configured_source_uid_map(cfg_ms)

    # Act & Assert: _extract_uid and _prepare_records resolve source PK / unique_id before foreign PK attributes (including case mismatch) and never overwrite foreign PKs
    assert (
        inc_mod._extract_uid(
            {"source_dataset": "b", "b_id": "99", "a_id": "foreign_1"}, uid_cols, source_uid_map=src_uid_map
        )
        == "99"
    )
    assert (
        inc_mod._extract_uid(
            {"source_dataset": "b", "unique_id": "b:100", "a_id": "foreign_2"}, uid_cols, source_uid_map=src_uid_map
        )
        == "b:100"
    )
    prep = inc_mod._prepare_records(
        [{"source_dataset": "b", "b_id": "99", "a_id": "foreign_1"}],
        is_ms=True,
        uid_cols=uid_cols,
        source_uid_map=src_uid_map,
    )
    assert (prep[0]["unique_id"], prep[0]["b_id"], prep[0]["a_id"]) == ("b:99", "b:99", "foreign_1")
    cfg_case = {**cfg_ms, "sources": [{"name": "a", "unique_id_col": "a_id"}, {"name": "b", "unique_id_col": "B_ID"}]}
    case_cols, case_map = inc_mod._configured_uid_cols(cfg_case), inc_mod._configured_source_uid_map(cfg_case)
    assert (
        inc_mod._extract_uid({"source_dataset": "b", "b_id": "r10", "a_id": "99"}, case_cols, source_uid_map=case_map)
        == "r10"
    )
    prep_case = inc_mod._prepare_records(
        [{"source_dataset": "b", "b_id": "r10", "a_id": "99"}], is_ms=True, uid_cols=case_cols, source_uid_map=case_map
    )
    assert (prep_case[0]["unique_id"], prep_case[0]["b_id"], prep_case[0]["a_id"]) == ("b:r10", "b:r10", "99")

    con.execute(
        "CREATE OR REPLACE TABLE src_a (a_id VARCHAR, first_name VARCHAR); INSERT INTO src_a VALUES ('1', 'Alice'); "
        "CREATE OR REPLACE TABLE src_b (b_id VARCHAR, a_id VARCHAR, first_name VARCHAR); INSERT INTO src_b VALUES ('10', '1', 'Alice'); "
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c_a', 'a:1');"
    )
    res_ms = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {
                "source_dataset": "b",
                "b_id": "99",
                "a_id": "1",
                "candidate_links": [{"target_uid": "a:1", "match_weight": 5.0}],
            }
        ],
        clusters_table="clusters",
        existing_edges_table="missing_scored_pairs",
        threshold_weight=0.0,
        persist=False,
    )
    assert res_ms["assigned"] == [{"unique_id": "b:99", "cluster_id": "c_a", "status": "joined"}]

    # Arrange: 1-source link_only and 2-source dedupe_only with colon UIDs and no source_dataset
    su.drop_rel(con, "clusters")
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'urn:1'), ('c2', 'urn:2');"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "entities"}]}
    )
    assert inc_mod._detect_multisource(con, temp_project_store, "clusters", "missing_edges") is False
    res_ss = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {
                "unique_id": "urn:3",
                "source_dataset": "entities",
                "candidate_links": [{"target_uid": "urn:1", "match_weight": 5.0}],
            }
        ],
        clusters_table="clusters",
        existing_edges_table="missing_scored_pairs",
        threshold_weight=0.0,
        persist=False,
    )
    assert res_ss["assigned"] == [{"unique_id": "urn:3", "cluster_id": "c1", "status": "joined"}]

    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "entities"}, {"name": "other"}],
        }
    )
    assert inc_mod._detect_multisource(con, temp_project_store, "clusters", "missing_edges") is False


def test_incremental_case_insensitive_source_dataset_uid_resolution(temp_project_store: ProjectStore) -> None:
    """Verify incremental matching handles differently cased source_dataset values and uppercase SOURCE_DATASET / TARGET_SOURCE_DATASET keys."""
    # Arrange
    con = temp_project_store.get_duckdb_connection()
    cfg = {
        **temp_project_store.read_config(),
        "link_mode": "link_and_dedupe",
        "sources": [{"name": "Sales_A", "unique_id_col": "a_id"}, {"name": "Sales_B", "unique_id_col": "b_id"}],
    }
    temp_project_store.write_config(cfg)
    uid_cols = inc_mod._configured_uid_cols(cfg)
    src_uid_map = inc_mod._configured_source_uid_map(cfg)
    src_canon_map = inc_mod._configured_source_canon_map(cfg)
    rec_lower = {"source_dataset": "sales_b", "b_id": "10", "a_id": "99"}
    rec_upper_key = {"SOURCE_DATASET": "Sales_B", "b_id": "11", "a_id": "99"}

    # Act & Assert: _extract_uid and _prepare_records resolve own PK and canonical cfg casing
    assert inc_mod._extract_uid(rec_lower, uid_cols, source_uid_map=src_uid_map) == "10"
    assert inc_mod._extract_uid(rec_upper_key, uid_cols, source_uid_map=src_uid_map) == "11"
    prep = inc_mod._prepare_records(
        [rec_lower, rec_upper_key],
        is_ms=True,
        uid_cols=uid_cols,
        source_uid_map=src_uid_map,
        source_canon_map=src_canon_map,
    )
    assert (prep[0]["unique_id"], prep[0]["b_id"], prep[0]["a_id"]) == ("Sales_B:10", "Sales_B:10", "99")
    assert (prep[1]["unique_id"], prep[1]["b_id"], prep[1]["a_id"]) == ("Sales_B:11", "Sales_B:11", "99")
    assert inc_mod._qualify_uid("sales_a:1", None, True, src_canon_map) == "Sales_A:1"
    assert inc_mod._qualify_uid("SRC_sales_a:1", None, True, src_canon_map) == "Sales_A:1"
    assert inc_mod._qualify_uid("urn:1", None, True, src_canon_map) == "urn:1"

    # Arrange & Act: end-to-end match_incremental_subgraph with uppercase keys, lowercase candidate target_source_dataset, and bridge
    con.execute(
        "CREATE OR REPLACE TABLE src_Sales_A (a_id VARCHAR, first_name VARCHAR); INSERT INTO src_Sales_A VALUES ('1', 'Alice'), ('2', 'Bob'); "
        "CREATE OR REPLACE TABLE src_Sales_B (b_id VARCHAR, a_id VARCHAR, first_name VARCHAR); "
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c_a', 'Sales_A:1'), ('c_b', 'Sales_A:2');"
    )
    res = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {
                "source_dataset": "sales_b",
                "b_id": "10",
                "a_id": "99",
                "candidate_links": [{"target_uid": "1", "TARGET_SOURCE_DATASET": "sales_a", "match_weight": 5.0}],
            },
            {
                "SOURCE_DATASET": "sales_b",
                "b_id": "11",
                "a_id": "99",
                "candidate_links": [
                    {"target_uid": "1", "source_dataset": "sales_a", "match_weight": 5.0},
                    {"target_uid": "2", "target_source_dataset": "SALES_A", "match_weight": 4.0},
                ],
            },
        ],
        clusters_table="clusters",
        existing_edges_table="missing_scored_pairs",
        threshold_weight=0.0,
        persist=False,
    )

    # Assert
    assert {"unique_id": "Sales_B:10", "cluster_id": "c_a", "status": "joined"} in res["assigned"]
    assert {"unique_id": "Sales_B:11", "cluster_id": "Sales_B:11", "status": "bridge_pending"} in res["assigned"]
    assert len(res["bridges_queued"]) == 1
    assert (res["bridges_queued"][0]["uid"], res["bridges_queued"][0]["src"]) == ("11", "Sales_B")


def test_incremental_case_insensitive_prefix_alias_and_sql_lookups(temp_project_store: ProjectStore) -> None:
    """Verify case-insensitive SRC_/NORM_ prefix stripping, alias resolution, and SQL lookups across incremental matching."""
    # Arrange
    cfg = {
        **temp_project_store.read_config(),
        "sources": [
            {"name": "Sales_A", "alias": "sa", "table": "customers_a", "unique_id_col": "a_id"},
            {"name": "Sales_B", "alias": "sb", "table": "customers_b", "unique_id_col": "b_id"},
        ],
    }
    temp_project_store.write_config(cfg)
    con = temp_project_store.get_duckdb_connection()
    uid_cols = inc_mod._configured_uid_cols(cfg)
    src_uid_map = inc_mod._configured_source_uid_map(cfg)
    src_canon_map = inc_mod._configured_source_canon_map(cfg)

    # Assert: _qualify_uid, _extract_uid, _prepare_records strip SRC_/NORM_ case-insensitively and map aliases
    assert inc_mod._qualify_uid("10", "SRC_Sales_B", True, src_canon_map) == "Sales_B:10"
    assert inc_mod._qualify_uid("Sales_B:10", "NORM_sb", True, src_canon_map) == "Sales_B:10"
    assert inc_mod._qualify_uid("NORM_sb:10", "SRC_sb", True, src_canon_map) == "Sales_B:10"
    assert inc_mod._qualify_uid("SRC_sa:1", None, True, src_canon_map) == "Sales_A:1"
    assert inc_mod._qualify_uid("NORM_Sales_B:10", None, True, src_canon_map) == "Sales_B:10"
    rec_prefixed = {"source_dataset": "SRC_sb", "b_id": "10", "a_id": "99", "first_name": "Alice"}
    assert (
        inc_mod._extract_uid(rec_prefixed, uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map) == "10"
    )
    prep = inc_mod._prepare_records(
        [rec_prefixed], is_ms=True, uid_cols=uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map
    )
    assert (prep[0]["unique_id"], prep[0]["b_id"]) == ("Sales_B:10", "Sales_B:10")

    # Arrange: single-source vs multi-source detection, mixed-case/alias SQL tables
    con.execute(
        "CREATE OR REPLACE TABLE customers_a (a_id VARCHAR, first_name VARCHAR); "
        "INSERT INTO customers_a VALUES ('1', 'Alice'), ('2', 'Bob'); "
        "CREATE OR REPLACE TABLE customers_b (b_id VARCHAR, a_id VARCHAR, first_name VARCHAR); "
        "INSERT INTO customers_b VALUES ('20', '0', 'Alice'); "
        "CREATE OR REPLACE TABLE clusters_plain (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_plain VALUES ('c_a', 'SRC_sa:1'), ('c_b', 'NORM_sales_b:20'); "
        "CREATE OR REPLACE TABLE clusters_ms (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO clusters_ms VALUES ('c_a', '1', 'SRC_sa'), ('c_b', '20', 'NORM_sb'); "
        "CREATE OR REPLACE TABLE scored_single (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_single VALUES ('SRC_Sales_A', '1', 'sa', '2', 4.0); "
        "CREATE OR REPLACE TABLE scored_multi (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_multi VALUES ('SRC_sa', '1', 'NORM_Sales_B', '20', 5.5);"
    )

    # Assert: _detect_multisource collapses SRC_/NORM_ prefixes and configured aliases case-insensitively
    con.execute(
        "CREATE OR REPLACE TABLE scored_single_ci (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_single_ci VALUES ('SRC_Sales_A', '1', 'sales_a', '2', 4.0);"
    )
    assert inc_mod._detect_multisource(con, None, "clusters_missing", "scored_single_ci") is False
    temp_project_store.write_config({**cfg, "link_mode": "link_and_dedupe", "sources": [cfg["sources"][0]]})
    assert inc_mod._detect_multisource(con, temp_project_store, "clusters_missing", "scored_single") is False
    assert inc_mod._detect_multisource(con, None, "clusters_missing", "scored_multi") is True
    temp_project_store.write_config(cfg)

    # Assert: _fetch_existing_clusters_for_targets, _find_missing_link_edges, _match_unscored_against_table
    target_recs = [{"candidate_links": [{"target_uid": "SRC_sa:1"}, {"target_uid": "NORM_sb:20"}]}]
    cmap_plain = inc_mod._fetch_existing_clusters_for_targets(
        con, "clusters_plain", target_recs, {}, is_ms=True, source_canon_map=src_canon_map
    )
    cmap_ms = inc_mod._fetch_existing_clusters_for_targets(
        con, "clusters_ms", target_recs, {}, is_ms=True, source_canon_map=src_canon_map
    )
    assert cmap_plain == {"Sales_A:1": "c_a", "Sales_B:20": "c_b"}
    assert cmap_ms == {"Sales_A:1": "c_a", "Sales_B:20": "c_b"}

    found_edges = inc_mod._find_missing_link_edges(
        con,
        "scored_multi",
        [{"source_dataset": "SRC_sa", "a_id": "1"}],
        clusters_table="clusters_plain",
        threshold_weight=0.0,
        is_ms=True,
        cfg=cfg,
        uid_cols=uid_cols,
    )
    assert found_edges == {"1": [{"target_uid": "Sales_B:20", "match_weight": 5.5}]}

    src_canon_map_ci = inc_mod._effective_source_canon_map(con, temp_project_store, cfg)
    src_uid_map_ci = inc_mod._configured_source_uid_map(cfg)
    self_cand = {"b_id": "20", "source_dataset": "SRC_sb", "first_name": "Alice"}
    self_edges: dict[str, list[dict[str, object]]] = {}
    inc_mod._score_unscored_with_splink(
        con,
        [self_cand],
        ["customers_b"],
        self_edges,
        store=temp_project_store,
        cfg=cfg,
        threshold_weight=0.0,
        model_version="v0001",
        is_ms=True,
        uid_cols=uid_cols,
        src_uid_map=src_uid_map_ci,
        src_canon_map=src_canon_map_ci,
    )
    assert self_edges == {}

    new_cand = {"b_id": "10", "source_dataset": "SRC_sb", "first_name": "Alice"}
    b_edges: dict[str, list[dict[str, Any]]] = {}
    inc_mod._score_unscored_with_splink(
        con,
        [new_cand],
        ["customers_b"],
        b_edges,
        store=temp_project_store,
        cfg=cfg,
        threshold_weight=0.0,
        model_version="v0001",
        is_ms=True,
        uid_cols=uid_cols,
        src_uid_map=src_uid_map_ci,
        src_canon_map=src_canon_map_ci,
    )
    assert len(b_edges["10"]) == 1
    assert b_edges["10"][0]["target_uid"] == "Sales_B:20"
    assert float(b_edges["10"][0]["match_weight"]) > 0.0

    # Act & Assert: end-to-end match_incremental_subgraph with SRC_sb source_dataset strips SRC_ in bridge src
    res = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {
                "source_dataset": "SRC_sb",
                "b_id": "30",
                "a_id": "99",
                "candidate_links": [
                    {"target_uid": "1", "target_source_dataset": "NORM_sa", "match_weight": 5.0},
                    {"target_uid": "20", "target_source_dataset": "SRC_sb", "match_weight": 4.0},
                ],
            }
        ],
        clusters_table="clusters_plain",
        existing_edges_table="scored_multi",
        threshold_weight=0.0,
        persist=False,
    )
    assert {"unique_id": "Sales_B:30", "cluster_id": "Sales_B:30", "status": "bridge_pending"} in res["assigned"]
    assert res["bridges_queued"][0]["src"] == "Sales_B"


def test_incremental_view_overlay_shared_pk_and_empty_canon_map(temp_project_store: ProjectStore) -> None:
    """Verify view overlay deduplication, cross-source shared PKs, empty source_canon_map, and single-source target normalization."""
    # Arrange: Parquet-like DuckDB view without source_dataset + shared bare PK '20' across Sales_A and Sales_B
    cfg = {
        **temp_project_store.read_config(),
        "sources": [
            {"name": "Sales_A", "alias": "sa", "table": "customers_a", "unique_id_col": "a_id"},
            {"name": "Sales_B", "alias": "sb", "table": "customers_b", "unique_id_col": "b_id"},
        ],
    }
    temp_project_store.write_config(cfg)
    con = temp_project_store.get_duckdb_connection()
    uid_cols = inc_mod._configured_uid_cols(cfg)
    con.execute(
        "CREATE OR REPLACE TABLE customers_a (a_id VARCHAR, first_name VARCHAR); "
        "INSERT INTO customers_a VALUES ('1', 'Alice'), ('20', 'Bob'); "
        "CREATE OR REPLACE TABLE customers_b (b_id VARCHAR, first_name VARCHAR); "
        "INSERT INTO customers_b VALUES ('20', 'Bob'); "
        "CREATE OR REPLACE TABLE clusters_src_tbl (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_src_tbl VALUES ('c_a', 'SRC_Sales_A:1'), ('c_sa', 'SRC_sa:2'), ('c_bob', 'NORM_sa:20'); "
        "CREATE OR REPLACE VIEW clusters AS SELECT cluster_id, unique_id FROM clusters_src_tbl; "
        "CREATE OR REPLACE TABLE scored_ci (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_ci VALUES ('Sales_A', '1', 'Sales_B', '20', 5.5);"
    )

    # Act & Assert (1): cross-source shared PK '20' from SRC_sb matches customers_a ('20') via Splink predict_between, while SRC_sa:'20' excludes self
    sc_map_v = inc_mod._effective_source_canon_map(con, temp_project_store, cfg)
    su_map_v = inc_mod._configured_source_uid_map(cfg)
    cross_edges: dict[str, list[dict[str, Any]]] = {}
    inc_mod._score_unscored_with_splink(
        con,
        [{"b_id": "20", "source_dataset": "SRC_sb", "first_name": "Bob"}],
        ["customers_a"],
        cross_edges,
        store=temp_project_store,
        cfg=cfg,
        threshold_weight=0.0,
        model_version="v0001",
        is_ms=True,
        uid_cols=uid_cols,
        src_uid_map=su_map_v,
        src_canon_map=sc_map_v,
    )
    assert len(cross_edges["20"]) == 1
    assert cross_edges["20"][0]["target_uid"] == "Sales_A:20"
    assert float(cross_edges["20"][0]["match_weight"]) > 0.0
    same_src_edges: dict[str, list[dict[str, object]]] = {}
    inc_mod._score_unscored_with_splink(
        con,
        [{"a_id": "20", "source_dataset": "SRC_sa", "first_name": "Bob"}],
        ["customers_a"],
        same_src_edges,
        store=temp_project_store,
        cfg=cfg,
        threshold_weight=0.0,
        model_version="v0001",
        is_ms=True,
        uid_cols=uid_cols,
        src_uid_map=su_map_v,
        src_canon_map=sc_map_v,
    )
    assert same_src_edges == {}

    # Act & Assert (2): empty source_canon_map case-insensitive prefix comparisons in _find_missing_link_edges & _fetch_existing_clusters_for_targets
    ci_edges = inc_mod._find_missing_link_edges(
        con,
        "scored_ci",
        [{"source_dataset": "sales_a", "unique_id": "1"}],
        clusters_table="clusters",
        threshold_weight=0.0,
        is_ms=True,
        cfg=None,
    )
    assert ci_edges == {"1": [{"target_uid": "Sales_B:20", "match_weight": 5.5}]}
    ci_cl = inc_mod._fetch_existing_clusters_for_targets(
        con, "clusters", [{"candidate_links": [{"target_uid": "sales_a:1"}]}], {}, is_ms=True, source_canon_map={}
    )
    assert ci_cl == {"sales_a:1": "c_a"}

    # Act & Assert (3): DuckDB view overlay + persist_incremental_results deduplicates 'SRC_sa:2' -> 'Sales_A:2' without duplicating rows
    inc_mod.persist_incremental_results(
        con,
        temp_project_store,
        [{"unique_id": "Sales_A:2", "cluster_id": "c_merged"}],
        [],
        clusters_table="clusters",
        model_version="v0001",
    )
    rows = con.execute("SELECT unique_id, cluster_id FROM clusters ORDER BY unique_id").fetchall()
    assert rows == [("Sales_A:1", "c_a"), ("Sales_A:2", "c_merged"), ("Sales_A:20", "c_bob")]

    # Act & Assert (4): single-source (not is_ms) with source_canon_map normalizes target_uid before existing_cl lookup
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [cfg["sources"][0]]}
    )
    con.execute(
        "CREATE OR REPLACE TABLE clusters_single (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_single VALUES ('c_single', 'Sales_A:1');"
    )
    res_single = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[{"a_id": "99", "candidate_links": [{"target_uid": "SRC_sa:1", "match_weight": 5.0}]}],
        clusters_table="clusters_single",
        existing_edges_table="missing_edges",
        threshold_weight=0.0,
        persist=False,
    )
    assert {"unique_id": "99", "cluster_id": "c_single", "status": "joined"} in res_single["assigned"]


def test_incremental_symmetric_colon_uid_normalization_and_overlay(temp_project_store: ProjectStore) -> None:
    """Verify Python/SQL prefix normalization symmetry for single-source dedupe_only colon UIDs and empty-cfg multi-source mixed-case lookups/overlay."""
    # Arrange (1): single-source dedupe_only with cfg['sources'] populated and uppercase 'URN:*' colon UIDs
    con = temp_project_store.get_duckdb_connection()
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "entities"}]}
    )
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters VALUES ('c_urn1', 'URN:1'); "
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('URN:99', 'URN:1', 5.0);"
    )

    # Act & Assert (1): Python _lower_pfx and SQL _normalize_uid_col_sql keep 'URN:99'/'URN:1' intact when not is_ms
    assert inc_mod._lower_pfx("URN:99", is_ms=False, source_canon_map={"entities": "entities"}) == "URN:99"
    assert (
        inc_mod._lower_pfx("SRC_entities:99", is_ms=False, source_canon_map={"entities": "entities"}) == "entities:99"
    )
    edges_ss = inc_mod._find_missing_link_edges(
        con, "scored_pairs", [{"unique_id": "URN:99"}], store=temp_project_store, is_ms=False
    )
    assert edges_ss == {"URN:99": [{"target_uid": "URN:1", "match_weight": 5.0}]}
    cl_ss = inc_mod._fetch_existing_clusters_for_targets(
        con,
        "clusters",
        [{"candidate_links": [{"target_uid": "URN:1"}]}],
        {},
        is_ms=False,
        source_canon_map={"entities": "entities"},
    )
    assert cl_ss == {"URN:1": "c_urn1"}
    res_ss = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {"unique_id": "URN:99"},
            {"unique_id": "URN:100", "candidate_links": [{"target_uid": "URN:1", "match_weight": 4.5}]},
        ],
        clusters_table="clusters",
        existing_edges_table="scored_pairs",
        threshold_weight=0.0,
        persist=False,
    )
    assert {a["unique_id"]: a["cluster_id"] for a in res_ss["assigned"]} == {"URN:99": "c_urn1", "URN:100": "c_urn1"}

    # Arrange (2): multi-source without cfg['sources'] (empty source_canon_map) and mixed-case 'Sales_A:1' vs 'sales_a:1'
    inc_mod.rollback_incremental_staging(con, temp_project_store, clusters_table="clusters")
    temp_project_store.write_config({"link_mode": "link_and_dedupe"})
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters VALUES ('c_a', 'Sales_A:1'), ('c_b', 'Sales_B:2'); "
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('Sales_A:9', 'Sales_A:1', 5.0); "
        "CREATE OR REPLACE TABLE Sales_A (unique_id VARCHAR, first_name VARCHAR); "
        "INSERT INTO Sales_A VALUES ('1', 'Alice');"
    )

    # Act & Assert (2): _find_missing_link_edges, _fetch_existing_clusters_for_targets, attribute c_pref join & self-exclusion, and overlay ANTI JOIN / DELETE
    edges_ms = inc_mod._find_missing_link_edges(
        con, "scored_pairs", [{"unique_id": "sales_a:9"}], store=None, is_ms=True, cfg={}
    )
    assert edges_ms == {"sales_a:9": [{"target_uid": "Sales_A:1", "match_weight": 5.0}]}
    cl_ms = inc_mod._fetch_existing_clusters_for_targets(
        con, "clusters", [{"candidate_links": [{"target_uid": "sales_a:1"}]}], {}, is_ms=True, source_canon_map={}
    )
    assert cl_ms == {"sales_a:1": "c_a"}

    attr_edges: dict[str, list[dict[str, Any]]] = {}
    inc_mod._score_unscored_with_splink(
        con,
        [{"unique_id": "sales_a:8", "first_name": "Alice"}],
        ["Sales_A"],
        attr_edges,
        store=temp_project_store,
        cfg={},
        threshold_weight=0.0,
        model_version="v0001",
        is_ms=True,
        uid_cols=(),
        src_uid_map={},
        src_canon_map={},
    )
    assert len(attr_edges["sales_a:8"]) == 1
    assert attr_edges["sales_a:8"][0]["target_uid"] == "Sales_A:1"
    assert float(attr_edges["sales_a:8"][0]["match_weight"]) > 0.0
    self_only_edges: dict[str, list[dict[str, object]]] = {}
    inc_mod._score_unscored_with_splink(
        con,
        [{"unique_id": "sales_a:1", "first_name": "Alice"}],
        ["Sales_A"],
        self_only_edges,
        store=temp_project_store,
        cfg={},
        threshold_weight=0.0,
        model_version="v0001",
        is_ms=True,
        uid_cols=(),
        src_uid_map={},
        src_canon_map={},
    )
    assert self_only_edges == {}

    res_ms_seeded = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {"unique_id": "sales_a:9"},
            {"unique_id": "sales_b:10", "candidate_links": [{"target_uid": "sales_a:1", "match_weight": 5.0}]},
        ],
        clusters_table="clusters",
        existing_edges_table="scored_pairs",
        threshold_weight=0.0,
        persist=False,
    )
    assert {a["unique_id"]: a["cluster_id"] for a in res_ms_seeded["assigned"]} == {
        "Sales_A:9": "c_a",
        "sales_b:10": "c_a",
    }

    inc_mod.rollback_incremental_staging(con, temp_project_store, clusters_table="clusters")
    con.execute("DROP TABLE Sales_A;")
    res_ms_empty = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {"unique_id": "sales_a:9"},
            {"unique_id": "sales_b:10", "candidate_links": [{"target_uid": "sales_a:1", "match_weight": 5.0}]},
        ],
        clusters_table="clusters",
        existing_edges_table="scored_pairs",
        threshold_weight=0.0,
        persist=False,
    )
    assert {a["unique_id"]: a["cluster_id"] for a in res_ms_empty["assigned"]} == {
        "sales_a:9": "c_a",
        "sales_b:10": "c_a",
    }

    inc_mod.rollback_incremental_staging(con, temp_project_store, clusters_table="clusters")
    inc_mod._stage_incremental_overlay(
        con, [{"unique_id": "sales_a:1", "cluster_id": "c_merged"}], "clusters", is_ms=True, source_canon_map={}
    )
    merge_sql = inc_mod._stage_incremental_overlay(
        con, [{"unique_id": "Sales_A:1", "cluster_id": "c_final"}], "clusters", is_ms=True, source_canon_map={}
    )
    rows = con.execute(f"SELECT unique_id, cluster_id FROM ({merge_sql}) ORDER BY LOWER(unique_id)").fetchall()
    assert rows == [("Sales_A:1", "c_final"), ("Sales_B:2", "c_b")]

    # Arrange & Act & Assert (3): _effective_source_canon_map seeds from discovered entity tables before cfg overrides
    con.execute("CREATE OR REPLACE TABLE src_Sales_C (unique_id VARCHAR);")
    seeded = inc_mod._effective_source_canon_map(con, temp_project_store, {})
    assert seeded["sales_c"] == "Sales_C"
    overridden = inc_mod._effective_source_canon_map(
        con, temp_project_store, {"sources": [{"name": "Sales_C_Canon", "table": "src_Sales_C"}]}
    )
    assert overridden["sales_c"] == "Sales_C_Canon"


def test_incremental_trained_splink_predict_within_between_and_cluster_weights(
    temp_project_store: ProjectStore,
) -> None:
    """Verify trained Splink 5 predict_within/predict_between with TF lookups, touched-subgraph clustering, and cluster match weight summaries."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE src_people (unique_id VARCHAR, first_name VARCHAR, city VARCHAR); "
        "INSERT INTO src_people VALUES ('p1', 'Alice', 'London'), ('p2', 'Alice', 'London'), ('p99', 'Bob', 'Paris'), ('p_s', 'Zara', 'Rome'); "
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters VALUES ('c1', 'p1'), ('c1', 'p2'), ('c_untouched', 'p99'), ('p_s', 'p_s'); "
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('p1', 'p2', 6.4), ('p1', 'p99', -4.0);"
    )
    trained_settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.01,
        "comparisons": [
            {
                "output_column_name": "first_name",
                "comparison_levels": [
                    {
                        "sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                        "label_for_charts": "Null",
                        "is_null_level": True,
                    },
                    {
                        "sql_condition": '"first_name_l" = "first_name_r"',
                        "label_for_charts": "Exact",
                        "m_probability": 0.95,
                        "u_probability": 0.005,
                        "tf_adjustment_column": "first_name",
                        "tf_adjustment_weight": 0.5,
                    },
                    {
                        "sql_condition": "ELSE",
                        "label_for_charts": "Else",
                        "m_probability": 0.05,
                        "u_probability": 0.995,
                    },
                ],
            },
            {
                "output_column_name": "city",
                "comparison_levels": [
                    {
                        "sql_condition": '"city_l" IS NULL OR "city_r" IS NULL',
                        "label_for_charts": "Null",
                        "is_null_level": True,
                    },
                    {
                        "sql_condition": '"city_l" = "city_r"',
                        "label_for_charts": "Exact",
                        "m_probability": 0.9,
                        "u_probability": 0.01,
                    },
                    {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.1, "u_probability": 0.99},
                ],
            },
        ],
        "blocking_rules_to_generate_predictions": [
            {"blocking_rule": 'l."first_name" = r."first_name"'},
            {"blocking_rule": 'l."city" = r."city"'},
        ],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json=trained_settings)
        )
        sess.commit()

    # d1 matches existing p1 (predict_between); d2 & d3 match only each other (predict_within); d4 is singleton
    deltas = [
        {"unique_id": "d1", "first_name": "Alice", "city": "London"},
        {"unique_id": "d2", "first_name": "Charlie", "city": "Berlin"},
        {"unique_id": "d3", "first_name": "Charlie", "city": "Berlin"},
        {"unique_id": "d4", "first_name": "Unmatched", "city": "Tokyo"},
    ]
    res = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=deltas,
        clusters_table="clusters",
        threshold_weight=0.0,
        model_version="v1",
        persist=True,
    )
    by_u = {a["unique_id"]: a for a in res["assigned"]}
    assert (by_u["d1"]["cluster_id"], by_u["d1"]["status"]) == ("c1", "joined")
    assert by_u["d2"]["cluster_id"] == by_u["d3"]["cluster_id"]
    assert (by_u["d2"]["status"], by_u["d3"]["status"]) == ("joined", "joined")
    assert (by_u["d4"]["cluster_id"], by_u["d4"]["status"]) == ("d4", "singleton")
    assert res["touched_clusters"] == ["c1"]
    cl_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
    assert (cl_map["p99"], cl_map["p_s"], len(cl_map)) == ("c_untouched", "p_s", 8)

    # Verify Splink-persisted delta edges (between & within) populate density, weights, and get_cluster_detail without manual INSERT
    d2_cid = str(by_u["d2"]["cluster_id"])
    cl_rows = {c["cluster_id"]: c for c in list_clusters(limit=100, store=temp_project_store)}
    assert cl_rows["c1"].min_weight is not None
    assert 0.0 < cl_rows["c1"].min_weight < 6.4
    assert cl_rows["c1"]["max_weight"] == pytest.approx(6.4)
    assert cl_rows["c1"]["density"] == pytest.approx(1.0)
    assert cl_rows[d2_cid]["density"] == pytest.approx(1.0)
    assert (d2_min := cl_rows[d2_cid].min_weight) is not None
    assert d2_min > 0.0
    assert cl_rows["c_untouched"]["min_weight"] is None
    assert cl_rows["c_untouched"]["max_weight"] is None
    assert cl_rows["c_untouched"]["mean_weight"] is None
    detail = get_cluster_detail(cluster_id="c1", store=temp_project_store)
    assert len(detail["edges"]) == 3
    assert detail["max_weight"] == pytest.approx(6.4)
    assert any("d1" in {str(e.get("unique_id_l")), str(e.get("unique_id_r"))} for e in detail["edges"])
    d2_detail = get_cluster_detail(cluster_id=d2_cid, store=temp_project_store)
    assert len(d2_detail["edges"]) == 1
    assert d2_detail["min_weight"] == pytest.approx(d2_min)


@pytest.mark.asyncio
async def test_exported_clusters_weights_bridge_within_isolation_and_clean_col_fallback(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify exported clusters include min/max/mean weights, predict_within ignores bridge_pending targets, and __clean falls back to raw attr."""
    del tmp_path
    assert inc_mod._ci_record_val({"first_name": "Alice"}, "first_name__clean") == "Alice"
    assert inc_mod._ci_record_val({"first_name__clean": None, "first_name": "Alice"}, "first_name__clean") is None

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE norm_people (unique_id VARCHAR, first_name__clean VARCHAR, city VARCHAR, tag VARCHAR); "
        "INSERT INTO norm_people VALUES ('p1', 'Alice', 'London', NULL), ('p2', 'Bob', 'Paris', NULL); "
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters VALUES ('c1', 'p1'), ('c2', 'p2'), ('c3', 'p3'), ('c3', 'p4'); "
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('p3', 'p4', 5.5), ('p1', 'p2', -3.0);"
    )
    clean_settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.1,
        "comparisons": [
            {
                "output_column_name": "first_name__clean",
                "comparison_levels": [
                    {
                        "sql_condition": '"first_name__clean_l" IS NULL OR "first_name__clean_r" IS NULL',
                        "label_for_charts": "Null",
                        "is_null_level": True,
                    },
                    {
                        "sql_condition": '"first_name__clean_l" = "first_name__clean_r"',
                        "label_for_charts": "Exact",
                        "m_probability": 0.95,
                        "u_probability": 0.005,
                    },
                    {
                        "sql_condition": "ELSE",
                        "label_for_charts": "Else",
                        "m_probability": 0.05,
                        "u_probability": 0.995,
                    },
                ],
            },
            {
                "output_column_name": "city",
                "comparison_levels": [
                    {
                        "sql_condition": '"city_l" IS NULL OR "city_r" IS NULL',
                        "label_for_charts": "Null",
                        "is_null_level": True,
                    },
                    {
                        "sql_condition": '"city_l" = "city_r"',
                        "label_for_charts": "Exact",
                        "m_probability": 0.95,
                        "u_probability": 0.005,
                    },
                    {
                        "sql_condition": "ELSE",
                        "label_for_charts": "Else",
                        "m_probability": 0.05,
                        "u_probability": 0.995,
                    },
                ],
            },
            {
                "output_column_name": "tag",
                "comparison_levels": [
                    {
                        "sql_condition": '"tag_l" IS NULL OR "tag_r" IS NULL',
                        "label_for_charts": "Null",
                        "is_null_level": True,
                    },
                    {
                        "sql_condition": '"tag_l" = "tag_r"',
                        "label_for_charts": "Exact",
                        "m_probability": 0.95,
                        "u_probability": 0.005,
                    },
                    {
                        "sql_condition": "ELSE",
                        "label_for_charts": "Else",
                        "m_probability": 0.05,
                        "u_probability": 0.995,
                    },
                ],
            },
        ],
        "blocking_rules_to_generate_predictions": [
            {"blocking_rule": 'l."first_name__clean" = r."first_name__clean"'},
            {"blocking_rule": 'l."city" = r."city"'},
            {"blocking_rule": 'l."tag" = r."tag"'},
        ],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json=clean_settings)
        )
        sess.commit()

    # 1) Raw delta record with 'first_name' (no '__clean' key) matches norm_people.first_name__clean
    res_clean = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[{"unique_id": "d_clean", "first_name": "Alice", "city": "London"}],
        clusters_table="clusters",
        threshold_weight=0.0,
        model_version="v1",
        persist=False,
    )
    assert {a["unique_id"]: a["cluster_id"] for a in res_clean["assigned"]}["d_clean"] == "c1"
    inc_mod.rollback_incremental_staging(con, temp_project_store, clusters_table="clusters")

    # 2) bridge_pending isolation: N1 bridges c1 (Alice) & c2 (Paris) via predict_between; N2 matches only N1 on tag via predict_within -> N2 stays singleton
    res_br = match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {"unique_id": "n1_bridge", "first_name": "Alice", "city": "Paris", "tag": "shared_tag"},
            {"unique_id": "n2_within", "first_name": "Zed", "city": "Tokyo", "tag": "shared_tag"},
        ],
        clusters_table="clusters",
        threshold_weight=0.0,
        model_version="v1",
        persist=False,
    )
    by_br = {a["unique_id"]: a for a in res_br["assigned"]}
    assert by_br["n1_bridge"] == {"unique_id": "n1_bridge", "cluster_id": "n1_bridge", "status": "bridge_pending"}
    assert by_br["n2_within"] == {"unique_id": "n2_within", "cluster_id": "n2_within", "status": "singleton"}
    inc_mod.rollback_incremental_staging(con, temp_project_store, clusters_table="clusters")

    # 3) Exported cluster table via POST /api/v1/outputs/export includes min_weight, max_weight, mean_weight & drops temp view
    exp_dest = temp_project_store.project_dir / "exports" / "weighted_clusters.parquet"
    r_exp = await client.post(
        "/api/v1/outputs/export",
        json={"export_type": "clusters", "format": "parquet", "destination_path": str(exp_dest)},
    )
    assert r_exp.status_code == status.HTTP_202_ACCEPTED
    await wait_for_job_async(temp_project_store, r_exp.json()["job_id"])
    exp_tbl = pq.read_table(exp_dest)
    assert {"cluster_id", "unique_id", "min_weight", "max_weight", "mean_weight"} <= set(exp_tbl.column_names)
    rows_by_uid = {r["unique_id"]: r for r in exp_tbl.to_pylist()}
    assert rows_by_uid["p3"]["min_weight"] == pytest.approx(5.5)
    assert rows_by_uid["p3"]["max_weight"] == pytest.approx(5.5)
    assert rows_by_uid["p3"]["mean_weight"] == pytest.approx(5.5)
    assert rows_by_uid["p1"]["min_weight"] is None
    assert not con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fused_exp_clusters_%'"
    ).fetchall()


@pytest.mark.asyncio
async def test_bridges_api_returns_match_weights_source_dataset_and_dynamic_hairball_cutoff(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /outputs/bridges returns real match_weights + source_dataset, resolve handles legacy & 3+ candidates, and outputs honor hairball_node_cutoff."""
    from fused_engine.storage.models import BridgeResolution, Job

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE clusters (unique_id VARCHAR, cluster_id VARCHAR); "
        "INSERT INTO clusters VALUES ('1','c_alpha'),('2','c_alpha'),('10','c_beta'),('11','c_beta'),('30','c_gamma'),('31','c_gamma'),('32','c_gamma'),('33','c_gamma');"
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                applied=True,
                threshold_weight=0.0,
                settings_json={"link_type": "dedupe_only"},
                metrics_json={"hairball_node_cutoff": 3},
            )
        )
        sess.add(Job(id="j_legacy_br", kind="match_incremental", status="done", progress=1.0))
        sess.flush()
        sess.add(
            BridgeResolution(
                id="br_legacy",
                incremental_job_id="j_legacy_br",
                uid="u_leg",
                src="legacy_src",
                candidate_cluster_ids_json=["c_alpha", "c_beta"],
                status="pending",
            )
        )
        sess.commit()

    # Dynamic hairball_node_cutoff=3 marks size-4 c_gamma as hairball and caps get_cluster_detail
    cl_by_id = {c["cluster_id"]: c for c in list_clusters(limit=50, store=temp_project_store)}
    assert cl_by_id["c_gamma"]["is_oversized_hairball"] is True
    assert cl_by_id["c_alpha"]["is_oversized_hairball"] is False
    assert len(get_cluster_detail(cluster_id="c_gamma", store=temp_project_store)["records"]) == 3

    # Persist 3-candidate bridge with multiple edges to c_alpha (max weight 5.0 wins over 3.1)
    deltas = [
        {
            "unique_id": "202",
            "source_dataset": "delta_batch",
            "candidate_links": [
                {"target_uid": "1", "match_weight": 3.1},
                {"target_uid": "2", "match_weight": 5.0},
                {"target_uid": "10", "match_weight": 3.5},
                {"target_uid": "30", "match_weight": 4.25},
            ],
        }
    ]
    match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=deltas,
        clusters_table="clusters",
        threshold_weight=0.0,
        model_version="v1",
    )

    r_list = await client.get("/api/v1/outputs/bridges")
    assert r_list.status_code == 200
    by_uid = {b["record_id"]: b for b in r_list.json()}
    assert by_uid["u_leg"]["source_dataset"] == "legacy_src"
    assert by_uid["u_leg"]["candidate_cluster_ids"] == ["c_alpha", "c_beta"]
    assert by_uid["u_leg"]["match_weights"] == {}

    br_new = by_uid["202"]
    assert br_new["source_dataset"] == "delta_batch"
    assert br_new["candidate_cluster_ids"] == ["c_alpha", "c_beta", "c_gamma"]
    assert br_new["match_weights"] == {"c_alpha": 5.0, "c_beta": 3.5, "c_gamma": 4.25}

    r_res_new = await client.post(
        f"/api/v1/outputs/bridges/{br_new['id']}/resolve", json={"action": "attach", "target_cluster_id": "c_gamma"}
    )
    assert r_res_new.status_code == 200
    assert r_res_new.json()["status"] == "resolved"
    r_res_leg = await client.post(
        "/api/v1/outputs/bridges/br_legacy/resolve", json={"action": "attach", "target_cluster_id": "c_beta"}
    )
    assert r_res_leg.status_code == 200
    assert r_res_leg.json()["status"] == "resolved"
    assert (await client.get("/api/v1/outputs/bridges")).json() == []


def test_resolve_truth_table_and_col_concurrent_cursors(temp_project_store: ProjectStore) -> None:
    """Verify resolve_truth_table_and_col uses TEMP VIEW so 4 parallel read cursors do not collide."""
    from concurrent.futures import ThreadPoolExecutor

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE src_a (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_a VALUES ('1', 'c1'); CREATE OR REPLACE TABLE src_b (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_b VALUES ('2', 'c1');"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_and_dedupe", "sources": [{"name": "a"}, {"name": "b"}]}
    )

    def _probe() -> tuple[str, int]:
        with temp_project_store.get_duckdb_cursor() as cur:
            res = cl_runner.resolve_truth_table_and_col(cur, temp_project_store)
            assert res == ("_fuse_multi_truth", "unique_id", "cluster")
            cnt_row = cur.execute("SELECT COUNT(*) FROM _fuse_multi_truth").fetchone()
            return res[0], int(cnt_row[0]) if cnt_row else 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [fut.result() for fut in [pool.submit(_probe) for _ in range(4)]]
    assert results == [("_fuse_multi_truth", 2)] * 4


def _seed_incremental_10k_project(store: ProjectStore) -> duckdb.DuckDBPyConnection:
    from fused_engine.storage.models import Job

    con = store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE src_people (unique_id VARCHAR, first_name VARCHAR, surname VARCHAR); "
        "INSERT INTO src_people VALUES ('p1', 'Alice', 'Smith'); "
        "CREATE OR REPLACE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v0001 VALUES ('c_alice', 'p1'); "
        "CREATE OR REPLACE VIEW clusters AS SELECT cluster_id, unique_id FROM clusters_v0001; "
        "CREATE OR REPLACE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v0002 VALUES ('c_v2', 'p1');"
    )
    settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.05,
        "comparisons": [
            {
                "output_column_name": "first_name",
                "comparison_levels": [
                    {
                        "sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                        "label_for_charts": "Null",
                        "is_null_level": True,
                    },
                    {
                        "sql_condition": '"first_name_l" = "first_name_r"',
                        "label_for_charts": "Exact",
                        "m_probability": 0.95,
                        "u_probability": 0.01,
                    },
                    {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.05, "u_probability": 0.99},
                ],
            },
            {
                "output_column_name": "surname",
                "comparison_levels": [
                    {
                        "sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL',
                        "label_for_charts": "Null",
                        "is_null_level": True,
                    },
                    {
                        "sql_condition": '"surname_l" = "surname_r"',
                        "label_for_charts": "Exact",
                        "m_probability": 0.95,
                        "u_probability": 0.01,
                    },
                    {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.05, "u_probability": 0.99},
                ],
            },
        ],
        "blocking_rules_to_generate_predictions": [
            {"blocking_rule": 'l."first_name" = r."first_name" AND l."surname" = r."surname"'}
        ],
    }
    store.write_config(
        {
            **store.read_config(),
            "link_mode": "dedupe_only",
            "active_model_version": "v0001",
            "sources": [{"name": "people", "unique_id_col": "unique_id"}],
            "blocking": ['l."first_name" = r."first_name" AND l."surname" = r."surname"'],
        }
    )
    with store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, settings_json=settings))
        sess.add(ModelVersion(version="v0002", kind="em", applied=False, threshold_weight=0.0, settings_json=settings))
        sess.add(Job(id="j_inc_10k", kind="incremental_match", status="running", progress=0.0))
        sess.add(Job(id="j_inc_v2", kind="incremental_match", status="running", progress=0.0))
        sess.add(Job(id="j_inc_fail", kind="incremental_match", status="running", progress=0.0))
        sess.commit()
    return con


def test_unmocked_incremental_job_10k_chunks_attributes_rollback_and_non_active_model(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify >10k-row file_path _execute_incremental_job persists attributes, links across chunks, preserves active clusters on v2, and rolls back on error."""
    from fused_engine.api.routers import outputs as outputs_router
    from fused_engine.api.routers import outputs_export
    from fused_engine.predict import run_predict_job
    from fused_engine.schemas import IncrementalMatchRequest

    con = _seed_incremental_10k_project(temp_project_store)

    rows_csv = ["unique_id,first_name,surname", "d_1,Alice,Smith", "d_2,Zoe,CrossChunk"]
    rows_csv.extend(f"d_{i},First{i},Last{i}" for i in range(3, 10_004))
    rows_csv.append("d_10004,Zoe,CrossChunk")
    csv_10k = tmp_path / "delta_10k.csv"
    csv_10k.write_text("\n".join(rows_csv) + "\n", encoding="utf-8")

    outputs_router._execute_incremental_job(
        JobContext("j_inc_10k", "incremental_match", {}, temp_project_store, threading.Event()),
        temp_project_store,
        IncrementalMatchRequest(source_name="inc_10k", file_path=str(csv_10k)),
    )

    assert (temp_project_store.sources_dir / "inc_10k.parquet").is_file()
    assert con.execute("SELECT COUNT(*) FROM src_inc_10k").fetchone() == (10_004,)
    assert any(s.get("name") == "inc_10k" for s in (temp_project_store.read_config().get("sources") or ()))

    alice_detail = get_cluster_detail(cluster_id="c_alice", store=temp_project_store)
    by_uid_alice = {str(r["unique_id"]): r for r in alice_detail["records"]}
    assert (by_uid_alice["d_1"]["first_name"], by_uid_alice["d_1"]["surname"]) == ("Alice", "Smith")

    cl_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
    assert cl_map["d_2"] == cl_map["d_10004"]
    zoe_detail = get_cluster_detail(cluster_id=cl_map["d_2"], store=temp_project_store)
    assert {str(r["unique_id"]): (r["first_name"], r["surname"]) for r in zoe_detail["records"]} == {
        "d_2": ("Zoe", "CrossChunk"),
        "d_10004": ("Zoe", "CrossChunk"),
    }

    # Non-active v0002 incremental match must update clusters_v0002 without overwriting active "clusters"
    csv_v2 = tmp_path / "delta_v2.csv"
    csv_v2.write_text("unique_id,first_name,surname\nd_v2,Alice,Smith\n", encoding="utf-8")
    outputs_router._execute_incremental_job(
        JobContext("j_inc_v2", "incremental_match", {}, temp_project_store, threading.Event()),
        temp_project_store,
        IncrementalMatchRequest(source_name="inc_v2", file_path=str(csv_v2), model_version="v0002"),
    )
    v2_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters_v0002").fetchall())
    active_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
    assert v2_map["d_v2"] == "c_v2"
    assert "d_v2" not in active_map
    assert active_map["d_1"] == "c_alice"

    # Failure mid-persist rolls back delta source, Parquet, config, and clusters cleanly
    csv_fail = tmp_path / "delta_fail.csv"
    csv_fail.write_text("unique_id,first_name,surname\nd_fail,Alice,Smith\n", encoding="utf-8")

    def _boom_persist(*_a: Any, **_kw: Any) -> None:
        raise RuntimeError("persist boom")

    monkeypatch.setattr(outputs_export, "persist_incremental_results", _boom_persist)
    with pytest.raises(RuntimeError, match="persist boom"):
        outputs_router._execute_incremental_job(
            JobContext("j_inc_fail", "incremental_match", {}, temp_project_store, threading.Event()),
            temp_project_store,
            IncrementalMatchRequest(source_name="inc_fail", file_path=str(csv_fail)),
        )
    assert not su.table_exists(con, "src_inc_fail")
    assert not (temp_project_store.sources_dir / "inc_fail.parquet").exists()
    assert not any(s.get("name") == "inc_fail" for s in (temp_project_store.read_config().get("sources") or ()))
    assert "d_fail" not in dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())

    # Full Predict + Cluster on dedupe_only retains incremental_delta source records
    run_job_sync(
        temp_project_store,
        "score_full",
        {"mode": "full", "model_version": "v0001", "num_chunks": 1, "score_floor": -15.0},
        run_predict_job,
        job_id="j_pred_inc_10k",
    )
    run_job_sync(
        temp_project_store,
        "cluster",
        {"model_version": "v0001", "threshold_match_weight": 0.0},
        run_cluster_job,
        job_id="j_clust_inc_10k",
    )
    reclust_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
    assert {"p1", "d_1", "d_2", "d_10004"}.issubset(reclust_map)
    assert reclust_map["d_1"] == reclust_map["p1"]
    assert reclust_map["d_2"] == reclust_map["d_10004"]


def test_incremental_job_with_norm_source_shadowing_cross_10k_chunks(
    temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify >10k-row incremental match on an already-normalized source_name matches across chunks despite norm_<src> shadowing."""
    from fused_engine.api.routers import outputs as outputs_router
    from fused_engine.schemas import IncrementalMatchRequest
    from fused_engine.storage.models import Job

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE src_people (unique_id VARCHAR, first_name VARCHAR, surname VARCHAR); "
        "INSERT INTO src_people VALUES ('p1', 'Alice', 'Smith'); "
        "CREATE OR REPLACE TABLE norm_people (unique_id VARCHAR, first_name__clean VARCHAR, surname VARCHAR); "
        "INSERT INTO norm_people VALUES ('p1', 'Alice', 'Smith'); "
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters VALUES ('c_alice', 'p1');"
    )
    settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.05,
        "comparisons": [
            {
                "output_column_name": "first_name__clean",
                "comparison_levels": [
                    {
                        "sql_condition": '"first_name__clean_l" IS NULL OR "first_name__clean_r" IS NULL',
                        "label_for_charts": "Null",
                        "is_null_level": True,
                    },
                    {
                        "sql_condition": '"first_name__clean_l" = "first_name__clean_r"',
                        "label_for_charts": "Exact",
                        "m_probability": 0.95,
                        "u_probability": 0.01,
                    },
                    {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.05, "u_probability": 0.99},
                ],
            },
            {
                "output_column_name": "surname",
                "comparison_levels": [
                    {
                        "sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL',
                        "label_for_charts": "Null",
                        "is_null_level": True,
                    },
                    {
                        "sql_condition": '"surname_l" = "surname_r"',
                        "label_for_charts": "Exact",
                        "m_probability": 0.95,
                        "u_probability": 0.01,
                    },
                    {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.05, "u_probability": 0.99},
                ],
            },
        ],
        "blocking_rules_to_generate_predictions": [
            {"blocking_rule": 'l."first_name__clean" = r."first_name__clean" AND l."surname" = r."surname"'}
        ],
    }
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "people", "unique_id_col": "unique_id"}],
            "macros": [
                {
                    "id": "m1",
                    "name": "trim_fn",
                    "input_column": "first_name",
                    "output_column": "first_name__clean",
                    "steps": [{"type": "trim"}],
                }
            ],
            "blocking": ['l."first_name__clean" = r."first_name__clean" AND l."surname" = r."surname"'],
        }
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, settings_json=settings))
        sess.add(Job(id="j_inc_norm_10k", kind="incremental_match", status="running", progress=0.0))
        sess.commit()

    rows_csv = ["unique_id,first_name,surname", "d_2,Zoe,CrossNorm"]
    rows_csv.extend(f"d_{i},First{i},Last{i}" for i in range(3, 10_004))
    rows_csv.append("d_10004,Zoe,CrossNorm")
    csv_norm_10k = tmp_path / "norm_delta_10k.csv"
    csv_norm_10k.write_text("\n".join(rows_csv) + "\n", encoding="utf-8")

    outputs_router._execute_incremental_job(
        JobContext("j_inc_norm_10k", "incremental_match", {}, temp_project_store, threading.Event()),
        temp_project_store,
        IncrementalMatchRequest(source_name="people", file_path=str(csv_norm_10k)),
    )

    cl_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
    assert cl_map["d_2"] == cl_map["d_10004"]

    # Full Predict + Cluster after appending into normalized source retains delta records
    from fused_engine.predict import run_predict_job

    run_job_sync(
        temp_project_store,
        "score_full",
        {"mode": "full", "model_version": "v0001", "num_chunks": 1, "score_floor": -15.0},
        run_predict_job,
        job_id="j_pred_norm_10k",
    )
    run_job_sync(
        temp_project_store,
        "cluster",
        {"model_version": "v0001", "threshold_match_weight": 0.0},
        run_cluster_job,
        job_id="j_clust_norm_10k",
    )
    reclust_norm_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
    assert {"p1", "d_2", "d_10004"}.issubset(reclust_norm_map)
    assert reclust_norm_map["d_2"] == reclust_norm_map["d_10004"]


def test_multisource_custom_table_alias_cluster_metrics_and_resolved_export_path(
    temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify custom table/alias mixed with src_* and custom unique_id_col computes density/edges/weights/records and persists resolved_path."""
    from fused_engine.api.routers.outputs import execute_clusters_export_job
    from fused_engine.storage.models import Job

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE raw_crm (crm_pk VARCHAR, first_name VARCHAR); INSERT INTO raw_crm VALUES ('1', 'AliceCRM'); "
        "CREATE OR REPLACE TABLE src_erp (id VARCHAR, first_name VARCHAR); INSERT INTO src_erp VALUES ('2', 'BobERP'); "
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'crm:1'), ('c1', 'erp:2'); "
        "CREATE OR REPLACE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('raw_crm', '1', 'erp', '2', 6.25, 0.98);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [
                {"name": "crm", "table": "raw_crm", "alias": "crm_alias", "unique_id_col": "crm_pk"},
                {"name": "erp", "unique_id_col": "id"},
            ],
        }
    )

    cl = {c["cluster_id"]: c for c in list_clusters(limit=50, store=temp_project_store)}
    assert cl["c1"]["density"] == pytest.approx(1.0)
    assert cl["c1"]["min_weight"] == pytest.approx(6.25)
    assert cl["c1"]["max_weight"] == pytest.approx(6.25)
    assert cl["c1"]["mean_weight"] == pytest.approx(6.25)

    detail = get_cluster_detail(cluster_id="c1", store=temp_project_store)
    assert len(detail["edges"]) == 1
    assert detail["min_weight"] == pytest.approx(6.25)
    assert {r["first_name"] for r in detail["records"]} == {"AliceCRM", "BobERP"}

    # External Save As destination (H-01) writes directly to the validated absolute path and records resolved_path in Job.params_json
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            Job(
                id="j_exp_path",
                kind="export",
                params_json={"destination_path": str(tmp_path / "outside.xlsx")},
                status="running",
                progress=0.0,
            )
        )
        sess.commit()
    out_path = execute_clusters_export_job(
        JobContext(
            "j_exp_path",
            "export",
            {"export_type": "clusters", "format": "xlsx", "destination_path": str(tmp_path / "outside.xlsx")},
            temp_project_store,
            threading.Event(),
        )
    )
    expected_dest = (tmp_path / "outside.xlsx").resolve()
    assert out_path == expected_dest
    assert expected_dest.is_file()
    with temp_project_store.get_sqlite_session() as sess:
        j = sess.get(Job, "j_exp_path")
        assert j is not None
        assert (j.params_json or {}).get("resolved_path") == str(expected_dest)


@pytest.mark.asyncio
async def test_incremental_prenorm_macros_versioned_bridges_and_idless_batches(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify pre-scoring macros (in-place + derived), version-isolated bridge resolution, 1:1 link_only subgraph SBL, IDless multi-batch, and upsert rescore."""
    from fused_engine.api.routers import outputs as outputs_router
    from fused_engine.schemas import IncrementalMatchRequest
    from fused_engine.storage.models import Job

    con = temp_project_store.get_duckdb_connection()
    # 1) Pre-scoring macro normalization (lowercase + derived double_metaphone) + upsert stale-edge re-scoring
    con.execute(
        "CREATE OR REPLACE TABLE src_people (unique_id VARCHAR, first_name VARCHAR, surname VARCHAR); "
        "INSERT INTO src_people VALUES ('p1', 'Lola', 'Brown'), ('p_up', 'Wrong', 'Person'); "
        "CREATE OR REPLACE TABLE norm_people (unique_id VARCHAR, first_name VARCHAR, surname VARCHAR, surname_dm VARCHAR[]); "
        "INSERT INTO norm_people VALUES ('p1', 'lola', 'brown', double_metaphone('brown')), ('p_up', 'wrong', 'person', double_metaphone('person')); "
        "CREATE OR REPLACE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v0001 VALUES ('c_lola', 'p1'), ('p_up', 'p_up'); "
        "CREATE OR REPLACE VIEW clusters AS SELECT cluster_id, unique_id FROM clusters_v0001; "
        "CREATE OR REPLACE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v0002 VALUES ('c_v2_a', 'p1'), ('c_v2_b', 'p_up');"
    )
    # Seed a stale negative edge for p_up in on-disk versioned scored parquet to test both parquet edge persistence & upsert rescore
    v1_sdir = temp_project_store.pairs_dir / "h1" / "scored" / "v0001"
    v1_sdir.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY (SELECT 'p1'::VARCHAR AS unique_id_l, 'p_up'::VARCHAR AS unique_id_r, 'people'::VARCHAR AS source_dataset_l, 'people'::VARCHAR AS source_dataset_r, "
        f"-8.0::DOUBLE AS match_weight, 0.004::DOUBLE AS match_probability, '0'::VARCHAR AS match_key, 1::UBIGINT AS pair_id) "
        f"TO '{(v1_sdir / 'scored_slice_0_part_0.parquet').as_posix()}' (FORMAT PARQUET)"
    )
    settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.05,
        "comparisons": [
            {
                "output_column_name": "first_name",
                "comparison_levels": [
                    {
                        "sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                        "label_for_charts": "Null",
                        "is_null_level": True,
                    },
                    {
                        "sql_condition": '"first_name_l" = "first_name_r"',
                        "label_for_charts": "Exact",
                        "m_probability": 0.95,
                        "u_probability": 0.01,
                    },
                    {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.05, "u_probability": 0.99},
                ],
            },
            {
                "output_column_name": "surname_dm",
                "comparison_levels": [
                    {
                        "sql_condition": '"surname_dm_l" IS NULL OR "surname_dm_r" IS NULL',
                        "label_for_charts": "Null",
                        "is_null_level": True,
                    },
                    {
                        "sql_condition": ' len(list_intersect("surname_dm_l", "surname_dm_r")) > 0',
                        "label_for_charts": "Phonetic",
                        "m_probability": 0.9,
                        "u_probability": 0.02,
                    },
                    {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.1, "u_probability": 0.98},
                ],
            },
        ],
        "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."first_name" = r."first_name"'}],
    }
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "active_model_version": "v0001",
            "active_blocking_hash": "h1",
            "sources": [{"name": "people", "unique_id_col": "unique_id"}],
            "macros": [
                {
                    "id": "m_fn",
                    "name": "lc_fn",
                    "input_column": "first_name",
                    "output_column": "first_name",
                    "steps": [{"type": "trim"}, {"type": "lowercase"}],
                },
                {
                    "id": "m_dm",
                    "name": "dm_sn",
                    "input_column": "surname",
                    "output_column": "surname_dm",
                    "steps": [{"type": "double_metaphone"}],
                },
            ],
            "blocking": ['l."first_name" = r."first_name"'],
        }
    )
    temp_project_store.hydrate_views(con=con)
    con.execute("CREATE OR REPLACE VIEW clusters AS SELECT cluster_id, unique_id FROM clusters_v0001")
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, settings_json=settings))
        sess.add(ModelVersion(version="v0002", kind="em", applied=False, threshold_weight=0.0, settings_json=settings))
        sess.add(Job(id="j_prenorm", kind="incremental_match", status="done", progress=0.0))
        sess.add(Job(id="j_idless_1", kind="incremental_match", status="done", progress=0.0))
        sess.add(Job(id="j_idless_2", kind="incremental_match", status="done", progress=0.0))
        sess.commit()

    delta_csv = tmp_path / "prenorm.csv"
    delta_csv.write_text("unique_id,first_name,surname\nd_lola,  Lola ,Brown\np_up,Lola,Browne\n", encoding="utf-8")
    outputs_router._execute_incremental_job(
        JobContext("j_prenorm", "incremental_match", {}, temp_project_store, threading.Event()),
        temp_project_store,
        IncrementalMatchRequest(source_name="inc_prenorm", file_path=str(delta_csv)),
    )
    v1_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
    assert (v1_map["d_lola"], v1_map["p_up"]) == ("c_lola", "c_lola")
    assert (v1_sdir / "incremental_edges.parquet").is_file()
    detail_lola = get_cluster_detail(cluster_id="c_lola", store=temp_project_store)
    assert len(detail_lola["edges"]) >= 2

    # 2) ID-less multi-batch CSVs on same source_name do not overwrite Batch 1
    b1_csv, b2_csv = tmp_path / "no_id_1.csv", tmp_path / "no_id_2.csv"
    b1_csv.write_text("first_name,surname\nZane,One\nZara,Two\n", encoding="utf-8")
    b2_csv.write_text("first_name,surname\nZeke,Three\nZuri,Four\n", encoding="utf-8")
    outputs_router._execute_incremental_job(
        JobContext("j_idless_1", "incremental_match", {}, temp_project_store, threading.Event()),
        temp_project_store,
        IncrementalMatchRequest(source_name="idless_src", file_path=str(b1_csv)),
    )
    outputs_router._execute_incremental_job(
        JobContext("j_idless_2", "incremental_match", {}, temp_project_store, threading.Event()),
        temp_project_store,
        IncrementalMatchRequest(source_name="idless_src", file_path=str(b2_csv)),
    )
    assert con.execute("SELECT COUNT(*) FROM src_idless_src").fetchone() == (4,)

    # 3) Non-active v0002 bridge resolution mutates clusters_v0002 ONLY (leaves active v0001 untouched)
    match_incremental_subgraph(
        con=con,
        store=temp_project_store,
        new_records=[
            {
                "unique_id": "br_v2",
                "candidate_links": [
                    {"target_uid": "p1", "match_weight": 3.0},
                    {"target_uid": "p_up", "match_weight": 9.5},
                ],
            }
        ],
        clusters_table="clusters_v0002",
        existing_edges_table="missing_scored",
        threshold_weight=0.0,
        model_version="v0002",
        persist=True,
    )
    assert (await client.get("/api/v1/outputs/bridges")).json() == []
    assert (await client.get("/api/v1/outputs/bridges?model_version=v0001")).json() == []
    v2_bridges = (await client.get("/api/v1/outputs/bridges?model_version=v0002")).json()
    assert len(v2_bridges) == 1
    assert v2_bridges[0]["model_version"] == "v0002"
    # Attach without target_cluster_id selects highest-weight candidate ('c_v2_b' @ 9.5 > 'c_v2_a' @ 3.0) without touching active v0001
    r_res = await client.post(f"/api/v1/outputs/bridges/{v2_bridges[0]['id']}/resolve", json={"action": "attach"})
    assert r_res.status_code == 200
    assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters_v0002").fetchall())["br_v2"] == "c_v2_b"
    assert "br_v2" not in dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())

    # 3b) Updating a previously matched record so it no longer matches (force_rescore=True) does not resurrect stale edges
    unmatch_csv = tmp_path / "delta_unmatch.csv"
    unmatch_csv.write_text("unique_id,first_name,surname\np_up,Xavier,Unrelated\n", encoding="utf-8")
    outputs_router._execute_incremental_job(
        JobContext("j_unmatch", "incremental_match", {}, temp_project_store, threading.Event()),
        temp_project_store,
        IncrementalMatchRequest(source_name="people", file_path=str(unmatch_csv)),
    )
    assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())["p_up"] == "p_up"

    # 4) Invalid identifier in source_name rejected with 400
    r_bad_src = await client.post(
        "/api/v1/outputs/incremental", json={"source_name": "bad-name!", "file_path": str(b1_csv)}
    )
    assert r_bad_src.status_code == 400


def test_incremental_link_only_sbl_subgraph_and_force_rescore(tmp_path: Path) -> None:
    """Verify link_only 1:1 subgraph reclustering enforces <=1 record per source and prunes rescored UIDs on force_rescore=True."""
    with ProjectStore.open_project(tmp_path / "proj_sbl_inc") as sbl_store:
        scon = sbl_store.get_duckdb_connection()
        scon.execute(
            "CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('1', 'Alice'), ('2', 'Bob'); "
            "CREATE TABLE src_b (unique_id VARCHAR, name VARCHAR); INSERT INTO src_b VALUES ('10', 'Alice'); "
            "CREATE TABLE src_c (unique_id VARCHAR, name VARCHAR); INSERT INTO src_c VALUES ('1', 'Carol'); "
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c_ab', 'a:1'), ('c_ab', 'b:10'), ('a:2', 'a:2'), ('c:1', 'c:1'); "
            "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('a', '1', 'b', '10', 12.0);"
        )
        sbl_store.write_config(
            {
                **sbl_store.read_config(),
                "link_mode": "link_only",
                "sources": [{"name": "a"}, {"name": "b"}, {"name": "c"}],
            }
        )
        with sbl_store.get_sqlite_session() as s:
            s.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={
                        "link_type": "link_only",
                        "comparisons": [
                            {
                                "output_column_name": "name",
                                "comparison_levels": [
                                    {
                                        "sql_condition": '"name_l" IS NULL OR "name_r" IS NULL',
                                        "label_for_charts": "Null",
                                        "is_null_level": True,
                                    },
                                    {
                                        "sql_condition": '"name_l" = "name_r"',
                                        "label_for_charts": "Exact",
                                        "m_probability": 0.95,
                                        "u_probability": 0.01,
                                    },
                                    {
                                        "sql_condition": "ELSE",
                                        "label_for_charts": "Else",
                                        "m_probability": 0.05,
                                        "u_probability": 0.99,
                                    },
                                ],
                            }
                        ],
                        "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."name" = r."name"'}],
                    },
                )
            )
            s.commit()
        inc_mod._stage_incremental_edges_overlay(scon, [("c", "1", "c:1", "b", "10", "b:10", 4.0, 0.94)])
        sbl_res = match_incremental_subgraph(
            con=scon,
            store=sbl_store,
            new_records=[
                {
                    "unique_id": "99",
                    "source_dataset": "b",
                    "candidate_links": [{"target_uid": "1", "target_source_dataset": "a", "match_weight": 6.0}],
                },
                {
                    "unique_id": "98",
                    "source_dataset": "b",
                    "candidate_links": [{"target_uid": "2", "target_source_dataset": "a", "match_weight": 11.0}],
                },
                {
                    "unique_id": "97",
                    "source_dataset": "b",
                    "candidate_links": [{"target_uid": "2", "target_source_dataset": "a", "match_weight": 7.0}],
                },
            ],
            clusters_table="clusters",
            existing_edges_table="scored_pairs",
            threshold_weight=0.0,
            model_version="v0001",
            persist=True,
        )
        by_sbl = {a["unique_id"]: a for a in sbl_res["assigned"]}
        assert (by_sbl["b:99"]["status"], by_sbl["b:99"]["cluster_id"]) == ("singleton", "b:99")
        assert (by_sbl["b:98"]["status"], by_sbl["b:98"]["cluster_id"]) == ("joined", "a:2")
        assert (by_sbl["b:97"]["status"], by_sbl["b:97"]["cluster_id"]) == ("singleton", "b:97")
        sizes = [int(r[0]) for r in scon.execute("SELECT COUNT(*) FROM clusters GROUP BY cluster_id").fetchall()]
        assert max(sizes) <= 2
        # Overlapping bare IDs ('c','1') vs ('a','1') preserved ('a','1') <-> ('b','10')
        ab_edge = scon.execute(
            "SELECT match_weight FROM scored_pairs WHERE source_dataset_l = 'a' AND unique_id_l = '1' AND source_dataset_r = 'b' AND unique_id_r = '10'"
        ).fetchone()
        assert ab_edge == (12.0,)

        # Disk-backed scored_slice_0_part_0.parquet prunes rescored UIDs cleanly on force_rescore=True
        v_dir = sbl_store.pairs_dir / "incremental" / "scored" / "v0001"
        v_dir.mkdir(parents=True, exist_ok=True)
        scon.execute("DROP TABLE scored_pairs")
        slice_pq = v_dir / "scored_slice_0_part_0.parquet"
        scon.execute(
            f"COPY (SELECT 'a'::VARCHAR AS source_dataset_l, '1'::VARCHAR AS unique_id_l, 'b'::VARCHAR AS source_dataset_r, '10'::VARCHAR AS unique_id_r, 12.0::DOUBLE AS match_weight) TO '{slice_pq.as_posix()}' (FORMAT PARQUET)"
        )
        sbl_store.hydrate_views(con=scon)
        match_incremental_subgraph(
            con=scon,
            store=sbl_store,
            new_records=[{"unique_id": "10", "source_dataset": "b", "name": "UnrelatedZed"}],
            clusters_table="clusters",
            existing_edges_table="scored_pairs",
            threshold_weight=5.0,
            model_version="v0001",
            persist=True,
            force_rescore=True,
        )
        assert scon.execute(
            "SELECT COUNT(*) FROM scored_pairs WHERE unique_id_r = '10' OR unique_id_l = '10'"
        ).fetchone() == (0,)


def test_multisource_bridge_resolution_preserves_columns_and_model_package_synonyms(tmp_path: Path) -> None:
    """Integration check: multi-source custom-PK bridge resolution preserves source_dataset + extra cols, updates Job stats, and snapshots synonyms."""
    from fused_engine.libraries import SynonymStore
    from fused_engine.storage.models import BridgeResolution, Job

    with ProjectStore.open_project(tmp_path / "ms_br_proj") as store:
        con = store.get_duckdb_connection()
        pq_v1 = store.cache_dir / "clusters_v0001.parquet"
        store.write_parquet_atomic(
            "SELECT 'c_a' AS cluster_id, '10' AS entity_pk, 'crm' AS source_dataset, 'north' AS region UNION ALL SELECT 'c_b', '10', 'erp', 'south' UNION ALL SELECT 'c_c', '20', 'crm', 'east'",
            pq_v1,
            con=con,
            mount_view_as="clusters",
        )
        store.hydrate_views(con=con)
        store.write_config(
            {
                **store.read_config(),
                "link_mode": "link_and_dedupe",
                "unique_id_column_name": "entity_pk",
                "sources": [
                    {"name": "crm", "unique_id_col": "entity_pk"},
                    {"name": "erp", "unique_id_col": "entity_pk"},
                ],
            }
        )
        store.mark_stage_done("export")
        with store.get_sqlite_session() as s:
            s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
            s.add(
                Job(
                    id="j_int_br",
                    kind="incremental_match",
                    status="done",
                    params_json={"directly_attached": 2, "new_singletons": 1, "model_version": "v0001"},
                )
            )
            s.flush()
            s.add(
                BridgeResolution(
                    id="br_int_1",
                    incremental_job_id="j_int_br",
                    uid="10",
                    src="crm",
                    candidate_cluster_ids_json=["c_a", "c_c"],
                    status="pending",
                )
            )
            s.commit()

        res = resolve_bridge("br_int_1", BridgeResolveRequest(action="attach", target_cluster_id="c_c"), store=store)
        assert res.status == "resolved"

        disk_tbl = pq.read_table(pq_v1)
        assert {"cluster_id", "entity_pk", "source_dataset", "region"} <= set(disk_tbl.column_names)
        rows = sorted(
            zip(
                disk_tbl["source_dataset"].to_pylist(),
                disk_tbl["entity_pk"].to_pylist(),
                disk_tbl["cluster_id"].to_pylist(),
                disk_tbl["region"].to_pylist(),
                strict=True,
            )
        )
        assert rows == [("crm", "10", "c_c", "north"), ("crm", "20", "c_c", "east"), ("erp", "10", "c_b", "south")]
        assert store.get_stage_state()["export"]["status"] == "stale"

        with store.get_sqlite_session() as s:
            job_row = s.get(Job, "j_int_br")
            assert job_row is not None
            assert (job_row.params_json or {})["directly_attached"] == 3

        SynonymStore(store).create_synonym("address_terms", "st", "Street", scope="project")
        pkg = get_model_package(model_version="v0001", store=store)
        assert any(entry["term"] == "st" and entry["canonical"] == "Street" for entry in pkg.libraries_snapshot)
