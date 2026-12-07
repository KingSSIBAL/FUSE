"""Integration tests for multi-source link_only, dedupe_only, and link_and_dedupe pipelines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient

from fused_engine.api.deps import get_current_store, verify_token
from fused_engine.api.routers.dashboard import get_dashboard_kpis
from fused_engine.app import create_app
from fused_engine.cluster.incremental import match_incremental_subgraph
from fused_engine.cluster.runner import (
    compute_bcubed_metrics,
    compute_pairwise_truth_metrics,
    resolve_truth_table_and_col,
)
from fused_engine.ingest import register_source_view
from fused_engine.normalize import run_normalize_job
from fused_engine.splink_layer.slt_scoring import score_pair_waterfall_from_settings, score_pairs_wide
from fused_engine.sqlutil import resolve_input_tables
from fused_engine.storage.models import ModelVersion
from fused_engine.storage.store import ProjectStore

from .conftest import run_job_sync

if TYPE_CHECKING:
    from pathlib import Path


def _client_with_store(store: ProjectStore) -> tuple[Any, TestClient]:
    app = create_app()
    app.dependency_overrides[get_current_store] = lambda: store
    app.dependency_overrides[verify_token] = lambda: "test-token"
    return app, TestClient(app, base_url="http://127.0.0.1")


def test_cross_source_mapping_normalize_and_link_mode_staleness(tmp_path: Path) -> None:
    with ProjectStore.open_project(tmp_path / "proj_lad") as store:
        con, pq_a, pq_b = (
            store.get_duckdb_connection(),
            store.sources_dir / "src_a.parquet",
            store.sources_dir / "src_b.parquet",
        )
        con.execute(
            f"COPY (SELECT 1 AS unique_id,'Alice' AS first_name,'Smith' AS surname) TO '{pq_a.as_posix()}' (FORMAT PARQUET)"
        )
        con.execute(
            f"COPY (SELECT 10 AS unique_id,'LEGACY' AS surname,'ALICE' AS fname,'SMITH' AS lname) TO '{pq_b.as_posix()}' (FORMAT PARQUET)"
        )
        store.write_config(
            {
                **store.read_config(),
                "link_mode": "link_and_dedupe",
                "sources": [
                    {"name": "src_a", "file_path": str(pq_a), "unique_id_col": "unique_id"},
                    {"name": "src_b", "file_path": str(pq_b), "unique_id_col": "unique_id"},
                ],
                "macros": [
                    {
                        "id": "m_fn",
                        "name": "norm_fn",
                        "input_column": "first_name",
                        "output_column": "first_name_norm",
                        "steps": [{"type": "lowercase", "params": {}}],
                    }
                ],
            }
        )
        register_source_view(store, "src_a", pq_a, "unique_id")
        register_source_view(store, "src_b", pq_b, "unique_id")
        con.execute('CREATE TABLE "norm_src_a" AS SELECT * FROM "src_src_a"')
        app, client = _client_with_store(store)
        try:
            assert (
                client.put(
                    "/api/v1/sources/mapping",
                    json={"source_name": "src_a", "mapping": {"first_name": "fname", "surname": "lname"}},
                ).status_code
                == 200
            )
            assert con.execute('SELECT first_name, surname FROM "src_src_b"').fetchone() == ("ALICE", "SMITH")
            run_job_sync(store, "normalize", {"source_name": "src_b"}, run_normalize_job, job_id="norm_src_b")
            assert resolve_input_tables(con, store.read_config()) == {"src_a": "norm_src_a", "src_b": "norm_src_b"}
            assert con.execute('SELECT first_name_norm FROM "norm_src_b"').fetchone() == ("alice",)
            for st in ("ingest", "normalize", "blocking", "comparisons", "training", "export"):
                store.mark_stage_done(st)
            r_lm = client.put("/api/v1/projects/settings", json={"link_mode": "link_only"})
            assert r_lm.status_code == 200
            assert r_lm.json()["link_mode"] == "link_only"
            stages = store.get_stage_state()
            assert (stages["blocking"]["status"], stages["training"]["status"], stages["export"]["status"]) == (
                "stale",
                "stale",
                "stale",
            )
        finally:
            app.dependency_overrides.clear()


@pytest.mark.parametrize("link_type", ["link_only", "dedupe_only", "link_and_dedupe"])
def test_slt_scoring_across_link_modes(tmp_path: Path, link_type: str) -> None:
    with ProjectStore.open_project(tmp_path / f"slt_{link_type}") as store:
        con = store.get_duckdb_connection()
        lv = [
            {
                "sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                "label_for_charts": "Null",
                "is_null_level": True,
            },
            {
                "sql_condition": '"first_name_l" = "first_name_r"',
                "label_for_charts": "Exact",
                "m_probability": 0.9,
                "u_probability": 0.1,
            },
            {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.1, "u_probability": 0.9},
        ]
        settings: dict[str, Any] = {
            "link_type": link_type,
            "unique_id_column_name": "unique_id",
            "comparisons": [{"output_column_name": "first_name", "comparison_levels": lv}],
        }
        rec_l = {"unique_id": "1", "first_name": "Alice", "source_dataset": "src_a"}
        rec_r = {
            "unique_id": "2",
            "first_name": "Alice",
            "source_dataset": "src_b" if link_type != "dedupe_only" else "src_a",
        }
        rows = score_pairs_wide(con, settings, store.temp_dir, [(rec_l, rec_r)])
        wf = score_pair_waterfall_from_settings(con, settings, store.temp_dir, rec_l, rec_r)
        assert len(rows) == 1
        assert "match_weight" in rows[0]
        assert isinstance(wf, dict)


def test_multi_table_dashboard_bcubed_and_incremental_match(tmp_path: Path) -> None:
    with ProjectStore.open_project(tmp_path / "proj_multi_truth") as store:
        con = store.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_febrl4a AS SELECT 'rec-1-org' AS unique_id,'c_1' AS cluster,'Alice' AS given_name UNION ALL SELECT 'rec-2-org','c_2','Bob'; "
            "CREATE TABLE norm_febrl4b AS SELECT 'rec-1-dup' AS unique_id,'c_1' AS cluster,'Alice' AS given_name UNION ALL SELECT 'rec-2-dup','c_2','Bob'; "
            "CREATE TABLE scored_pairs AS SELECT 'norm_febrl4a' AS source_dataset_l,'rec-1-org' AS unique_id_l,'norm_febrl4b' AS source_dataset_r,'rec-1-dup' AS unique_id_r,8.5::DOUBLE AS match_weight,0.997::DOUBLE AS match_probability "
            "UNION ALL SELECT 'norm_febrl4a','rec-2-org','norm_febrl4b','rec-2-dup',7.2::DOUBLE,0.993::DOUBLE"
        )
        store.write_config(
            {
                **store.read_config(),
                "link_mode": "link_only",
                "sources": [
                    {"name": "febrl4a", "unique_id_col": "unique_id", "truth_col": "cluster"},
                    {"name": "febrl4b", "unique_id_col": "unique_id", "truth_col": "cluster"},
                ],
            }
        )
        with store.get_sqlite_session() as s:
            s.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    applied=True,
                    threshold_weight=2.0,
                    settings_json={"link_type": "link_only"},
                )
            )
            s.commit()
        kpis = get_dashboard_kpis(model_version=None, store=store)
        assert (kpis.total_records, kpis.precision, kpis.recall, kpis.f1) == (4, 1.0, 1.0, 1.0)
        assert resolve_truth_table_and_col(con, store) == ("_fuse_multi_truth", "unique_id", "cluster")
        assert (
            compute_pairwise_truth_metrics(
                con=con,
                scored_table="scored_pairs",
                truth_table="_fuse_multi_truth",
                truth_col="cluster",
                threshold_weight=2.0,
            )["f1"]
            == 1.0
        )
        con.execute(
            "CREATE TABLE clusters AS SELECT 'cl_1' AS cluster_id,'norm_febrl4a:rec-1-org' AS unique_id UNION ALL SELECT 'cl_1','norm_febrl4b:rec-1-dup' UNION ALL SELECT 'cl_2','norm_febrl4a:rec-2-org' UNION ALL SELECT 'cl_2','norm_febrl4b:rec-2-dup'"
        )
        assert compute_bcubed_metrics(
            con=con, clustered_table="clusters", truth_table="_fuse_multi_truth", truth_col="cluster"
        ) == {"b3_precision": 1.0, "b3_recall": 1.0, "b3_f1": 1.0}
    with ProjectStore.open_project(tmp_path / "proj_inc_attr") as s2:
        c2 = s2.get_duckdb_connection()
        c2.execute(
            "CREATE TABLE norm_people (unique_id VARCHAR, first_name VARCHAR, surname VARCHAR, city VARCHAR); INSERT INTO norm_people VALUES ('p1','Alice','Smith','London'),('p2','Bob','Jones','Manchester'); CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c_alice','p1'),('c_bob','p2')"
        )
        s2.write_config({**s2.read_config(), "sources": [{"name": "people", "unique_id_col": "unique_id"}]})
        res = match_incremental_subgraph(
            con=c2,
            store=s2,
            new_records=[
                {"unique_id": "d_alice", "first_name": "Alice", "surname": "Smith", "city": "London"},
                {"unique_id": "d_unique", "first_name": "Zelda", "surname": "Unmatched", "city": "Nowhere"},
            ],
            clusters_table="clusters",
            threshold_weight=2.0,
        )
        by_uid = {a["unique_id"]: a for a in res["assigned"]}
        assert (by_uid["d_alice"]["cluster_id"], by_uid["d_alice"]["status"], by_uid["d_unique"]["status"]) == (
            "c_alice",
            "joined",
            "singleton",
        )
