"""Focused unit tests for meta-blocking preview API, streaming OASIS parity, and dashboard OASIS fields."""

from __future__ import annotations

import contextlib
import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import select

from fused_engine.api.deps import get_current_store, verify_token
from fused_engine.api.routers.blocking import router as blocking_router
from fused_engine.api.routers.dashboard import router as dashboard_router
from fused_engine.api.routers.dashboard_holdout_eval import compute_oasis_holdout_metrics
from fused_engine.api.routers.review_rounds import router as review_rounds_router
from fused_engine.blocking import split_metablocking_rules
from fused_engine.predict import (
    apply_metablocking_to_blocked_files,
    build_metablocking_filter_sql,
    compute_blocking_hash,
)
from fused_engine.review import (
    compute_oasis_f1_propensities,
    compute_oasis_f1_propensities_duckdb,
    estimate_active_inference_metrics,
    estimate_active_inference_metrics_chunked,
    estimate_active_inference_metrics_duckdb,
)
from fused_engine.schemas import (
    MetablockingConfig,
    MetablockingPreviewRequest,
    MetablockingPreviewResponse,
    OasisActiveInferenceMetrics,
    ProjectConfigV1,
)
from fused_engine.storage.models import BlockingCache, Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore
from fused_engine.training import discover_holdout_pair_files

if TYPE_CHECKING:
    from pathlib import Path


def _build_client(store: ProjectStore) -> TestClient:
    app = FastAPI()
    app.include_router(blocking_router, prefix="/api/v1")
    app.include_router(review_rounds_router, prefix="/api/v1")
    app.include_router(dashboard_router, prefix="/api/v1")
    app.dependency_overrides[get_current_store] = lambda: store
    app.dependency_overrides[verify_token] = lambda: "test-token"
    return TestClient(app)


def test_metablocking_preview_endpoint_single_and_multisource(tmp_path: Path) -> None:
    store = ProjectStore.open_project(tmp_path / "mb_preview", project_name="MB Preview")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_people (unique_id VARCHAR, surname VARCHAR, city VARCHAR)")
        rows = [("1", "Alpha", "M"), ("2", "Alpha", "M"), *[(str(i), f"S{i}", "M") for i in range(3, 13)]]
        con.executemany("INSERT INTO norm_people VALUES (?, ?, ?)", rows)
    store.write_config(
        {
            "link_mode": "dedupe",
            "sources": [
                {
                    "name": "people",
                    "raw_table": "norm_people",
                    "norm_table": "norm_people",
                    "unique_id_col": "unique_id",
                }
            ],
            "blocking": [
                {"id": "r1", "rule_sql": "l.surname = r.surname", "enabled": True},
                {"id": "r2", "rule_sql": "l.city = r.city", "enabled": True},
            ],
        }
    )
    client = _build_client(store)

    # ARCS RCNP pruning drops the 12-row city='M' mega-block when max_block_size=4
    res = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "method": "arcs_rcnp", "k": 2, "max_block_size": 4},
    )
    assert res.status_code == 200
    body = MetablockingPreviewResponse.model_validate(res.json())
    assert body.method == "arcs_rcnp"
    assert body.k == 2
    assert body.max_block_size == 4
    assert body.kept_pairs == 1
    assert body.raw_pairs > body.kept_pairs
    assert body.edge_reduction_pct > 90.0

    # Disabled toggle returns 0% reduction
    res_off = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": False, "method": "cbs_cnp", "k": 5, "max_block_size": 50},
    )
    assert res_off.status_code == 200
    off_body = MetablockingPreviewResponse.model_validate(res_off.json())
    assert off_body.edge_reduction_pct == 0.0
    assert off_body.kept_pairs == off_body.raw_pairs

    # Explicit block_columns with empty rules
    res_cols = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={
            "enabled": True,
            "method": "cbs_cnp",
            "k": 3,
            "max_block_size": 20,
            "rules": [],
            "block_columns": ["surname"],
        },
    )
    assert res_cols.status_code == 200
    assert res_cols.json()["kept_pairs"] == 1

    # Multi-source preview
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_crm (unique_id VARCHAR, surname VARCHAR, city VARCHAR)")
        con.executemany("INSERT INTO norm_crm VALUES (?, ?, ?)", [("101", "Alpha", "M"), ("102", "Beta", "M")])
    store.write_config(
        {
            "link_mode": "link_only",
            "sources": [
                {
                    "name": "people",
                    "raw_table": "norm_people",
                    "norm_table": "norm_people",
                    "unique_id_col": "unique_id",
                },
                {"name": "crm", "raw_table": "norm_crm", "norm_table": "norm_crm", "unique_id_col": "unique_id"},
            ],
            "blocking": [{"id": "r1", "rule_sql": "l.surname = r.surname", "enabled": True}],
        }
    )
    res_ms = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "method": "arcs_rcnp", "k": 5, "max_block_size": 20},
    )
    assert res_ms.status_code == 200
    assert res_ms.json()["kept_pairs"] >= 1


def test_metablocking_preview_missing_tables_returns_422(tmp_path: Path) -> None:
    store = ProjectStore.open_project(tmp_path / "mb_empty", project_name="MB Empty")
    store.write_config({"sources": [], "blocking": []})
    client = _build_client(store)
    res = client.post("/api/v1/blocking/metablocking/preview", json=MetablockingPreviewRequest().model_dump())
    assert res.status_code == 422


def test_predict_metablocking_hash_and_multisource_filter(tmp_path: Path) -> None:
    cfg = ProjectConfigV1(metablocking=MetablockingConfig(enabled=True, method="cbs_cnp", k=8, max_block_size=120))
    assert cfg.metablocking is not None
    assert cfg.metablocking.method == "cbs_cnp"
    assert cfg.metablocking.k == 8

    with contextlib.closing(duckdb.connect(":memory:")) as con:
        con.execute("CREATE TABLE t1 (unique_id VARCHAR, surname VARCHAR)")
        con.execute("CREATE TABLE t2 (unique_id VARCHAR, surname VARCHAR)")
        con.executemany("INSERT INTO t1 VALUES (?, ?)", [("a1", "Smith"), ("a2", "Jones")])
        con.executemany("INSERT INTO t2 VALUES (?, ?)", [("b1", "Smith"), ("b2", "Brown")])
        h_off = compute_blocking_hash(con, {"s1": "t1", "s2": "t2"}, ["l.surname = r.surname"], link_type="link_only")
        h_on = compute_blocking_hash(
            con,
            {"s1": "t1", "s2": "t2"},
            ["l.surname = r.surname"],
            link_type="link_only",
            metablocking={"enabled": True, "method": "arcs_rcnp", "k": 5, "max_block_size": 100},
        )
        assert h_off != h_on

        bf = tmp_path / "blocked_slice_1_part_1.parquet"
        pq.write_table(
            pa.table(
                {
                    "source_dataset_l": ["s1", "s1"],
                    "unique_id_l": ["a1", "a2"],
                    "source_dataset_r": ["s2", "s2"],
                    "unique_id_r": ["b1", "b2"],
                }
            ),
            bf,
        )
        out = apply_metablocking_to_blocked_files(
            con,
            {"s1": "t1", "s2": "t2"},
            ["l.surname = r.surname"],
            [bf],
            uid_col="unique_id",
            link_type="link_only",
            mode="arcs_rcnp",
            k=5,
            max_block_size=100,
        )
        assert out == [bf]
        assert pq.read_metadata(bf).num_rows == 1
        assert apply_metablocking_to_blocked_files(con, {}, [], [], uid_col="unique_id", link_type="dedupe_only") == []


def test_oasis_streaming_chunked_and_duckdb_parity() -> None:
    probs = [0.05, 0.22, 0.49, 0.50, 0.65, 0.88, 0.97, 0.12, 0.53, 0.77]
    props_py = compute_oasis_f1_propensities(probs, threshold_p=0.5, exploration_floor=0.15)
    sample_idx = [0, 3, 5, 8]
    sample_y = [0, 1, 1, 0]
    sample_p = [props_py[i] for i in sample_idx]
    sample_rows = [(probs[i], float(y), sp) for i, y, sp in zip(sample_idx, sample_y, sample_p, strict=True)]

    expected = estimate_active_inference_metrics(probs, sample_idx, sample_y, sample_p, threshold_p=0.5)
    chunked = estimate_active_inference_metrics_chunked(
        [probs[:4], probs[4:7], probs[7:]], sample_rows, threshold_p=0.5
    )
    for k, v in expected.items():
        assert chunked[k] == pytest.approx(v, rel=1e-12, abs=1e-12)

    with contextlib.closing(duckdb.connect(":memory:")) as con:
        con.register("pop_tbl", pa.table({"match_probability": probs}))
        prop_tbl, n_pop = compute_oasis_f1_propensities_duckdb(
            con, "SELECT match_probability FROM pop_tbl", threshold_p=0.5, exploration_floor=0.15
        )
        assert n_pop == len(probs)
        props_db = [float(r[0]) for r in con.execute(f"SELECT propensity FROM {prop_tbl} ORDER BY row_idx").fetchall()]
        assert props_db == pytest.approx(props_py, rel=1e-12, abs=1e-12)

        est_db = estimate_active_inference_metrics_duckdb(
            con, "SELECT match_probability FROM pop_tbl", sample_rows, threshold_p=0.5
        )
        for k, v in expected.items():
            assert est_db[k] == pytest.approx(v, rel=1e-12, abs=1e-12)
        assert est_db["population_size"] == float(len(probs))
        assert est_db["sample_size"] == float(len(sample_rows))

        # Empty table handling & validation
        con.execute("CREATE TEMP TABLE empty_pop (match_probability DOUBLE)")
        empty_prop_tbl, n_empty = compute_oasis_f1_propensities_duckdb(con, "SELECT match_probability FROM empty_pop")
        assert n_empty == 0
        assert con.execute(f"SELECT COUNT(*) FROM {empty_prop_tbl}").fetchone() == (0,)
        empty_est = estimate_active_inference_metrics_duckdb(con, "SELECT match_probability FROM empty_pop", [])
        assert empty_est["f1"] == 0.0
        assert empty_est["population_size"] == 0.0

        # Streaming 100k rows inside DuckDB with O(1) Python memory
        large_est = estimate_active_inference_metrics_duckdb(
            con,
            "SELECT (i % 100)::DOUBLE / 100.0 AS match_probability FROM range(100000) AS t(i)",
            [(0.8, 1.0, 0.00001), (0.2, 0.0, 0.00001)],
            threshold_p=0.5,
        )
        assert large_est["population_size"] == 100_000.0
        assert 0.0 <= large_est["f1"] <= 1.0
        assert math.isfinite(large_est["total_matches"])

    # Validation checks
    assert estimate_active_inference_metrics_chunked([[]], [])["f1"] == 0.0
    with pytest.raises(ValueError, match="empty population"):
        estimate_active_inference_metrics_chunked([[]], [(0.5, 1.0, 0.5)])
    with pytest.raises(ValueError, match="threshold_p"):
        estimate_active_inference_metrics_chunked([probs], [], threshold_p=1.5)
    with pytest.raises(ValueError, match="non-positive"):
        estimate_active_inference_metrics_chunked([probs], [(0.5, 1.0, 0.0)])
    with pytest.raises(ValueError, match="threshold_p"):
        compute_oasis_f1_propensities_duckdb(
            duckdb.connect(":memory:"), "SELECT 0.5 AS match_probability", threshold_p=-0.1
        )


def test_dashboard_and_review_round_oasis_fields(tmp_path: Path) -> None:
    store = ProjectStore.open_project(tmp_path / "dash_oasis", project_name="Dash OASIS")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_people (unique_id VARCHAR, name VARCHAR)")
        con.executemany("INSERT INTO norm_people VALUES (?, ?)", [("1", "A"), ("2", "A"), ("3", "B"), ("4", "B")])
        con.execute(
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        con.executemany(
            "INSERT INTO scored_pairs VALUES (?, ?, ?, ?)",
            [("1", "2", 5.0, 0.969), ("3", "4", -3.0, 0.111), ("1", "3", 0.5, 0.58)],
        )
        con.execute("CREATE TABLE review_pool AS SELECT * FROM scored_pairs")

        # Direct unit check of compute_oasis_holdout_metrics (matched population, mismatched guard, and None fallback)
        decided = [
            {"clerical_match_score": 1.0, "found_by_blocking_rules": True, "match_weight": 5.0, "band_id": 1},
            {"clerical_match_score": 0.0, "found_by_blocking_rules": True, "match_weight": -3.0, "band_id": 0},
        ]
        m_matched = compute_oasis_holdout_metrics(con, decided, [1.0, 2.0], 0.0, scored_src='"scored_pairs"')
        assert m_matched["oasis_population_size"] == 3.0
        assert 0.0 <= m_matched["oasis_f1"] <= 1.0
        m_mismatch = compute_oasis_holdout_metrics(con, decided, [10.0, 10.0], 0.0, scored_src='"scored_pairs"')
        assert m_mismatch["oasis_population_size"] == 20.0
        assert 0.0 <= m_mismatch["oasis_f1"] <= 1.0
        m_fallback = compute_oasis_holdout_metrics(con, decided, [10.0, 10.0], 0.0, scored_src=None)
        assert m_fallback["oasis_sample_size"] == 2.0
        assert m_fallback["oasis_population_size"] == 20.0
        assert compute_oasis_holdout_metrics(con, [], [], 0.0) == {}

    store.write_config(
        {
            "link_mode": "dedupe",
            "sources": [
                {
                    "name": "people",
                    "raw_table": "norm_people",
                    "norm_table": "norm_people",
                    "unique_id_col": "unique_id",
                }
            ],
            "blocking": [{"id": "b1", "rule_sql": "l.name = r.name", "enabled": True}],
        }
    )
    now = datetime.now(UTC)
    with store.get_sqlite_session() as session:
        session.add(
            ModelVersion(version="v1", kind="em", settings_json={}, threshold_weight=0.0, applied=True, created_at=now)
        )
        session.add(LabelSet(id="ls_human", name="Active", kind="human", created_at=now))
        session.add(LabelSet(id="ls_ho", name="Holdout", kind="holdout", created_at=now))
        session.add(
            ReviewRound(
                id="rr_ho",
                label_set_id="ls_ho",
                model_in_version="v1",
                status="completed",
                record_ids_json=["1:2", "3:4"],
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [1, 1, 1, 1],
                    "pair_band": {"default:1:default:2": 3, "default:3:default:4": 1},
                },
                started_at=now,
                finished_at=now,
            )
        )
        session.flush()
        session.add(
            Label(
                label_set_id="ls_ho",
                round_id="rr_ho",
                uid_l="1",
                src_l="default",
                uid_r="2",
                src_r="default",
                clerical_match_score=1.0,
                reviewer="r",
                queue_source="holdout",
                created_at=now,
            )
        )
        session.add(
            Label(
                label_set_id="ls_ho",
                round_id="rr_ho",
                uid_l="3",
                src_l="default",
                uid_r="4",
                src_r="default",
                clerical_match_score=0.0,
                reviewer="r",
                queue_source="holdout",
                created_at=now,
            )
        )
        session.commit()

    client = _build_client(store)

    # Dashboard KPIs in holdout mode expose typed oasis_metrics
    kpi_res = client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout"})
    assert kpi_res.status_code == 200, kpi_res.text
    kpi_json = kpi_res.json()
    assert kpi_json["oasis_metrics"] is not None
    oasis_kpi = OasisActiveInferenceMetrics.model_validate(kpi_json["oasis_metrics"])
    assert oasis_kpi.sample_size == 2
    assert 0.0 <= oasis_kpi.f1 <= 1.0

    # Review round creation exposes typed oasis_metrics
    rr_res = client.post("/api/v1/review/rounds", json={"label_set_id": "ls_human", "sample_size": 2})
    assert rr_res.status_code == 200
    rr_json = rr_res.json()
    assert rr_json["oasis_metrics"] is not None
    oasis_rr = OasisActiveInferenceMetrics.model_validate(rr_json["oasis_metrics"])
    assert oasis_rr.population_size == 3
    assert 0.0 <= oasis_rr.f1 <= 1.0


def test_metablocking_preview_fallback_cols_and_invalid_rule_400(tmp_path: Path) -> None:
    store = ProjectStore.open_project(tmp_path / "mb_fb", project_name="MB Fallback")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_people (unique_id VARCHAR, surname VARCHAR)")
        con.executemany("INSERT INTO norm_people VALUES (?, ?)", [("1", "A"), ("2", "A"), ("3", "B")])
    store.write_config(
        {
            "link_mode": "dedupe",
            "sources": [
                {
                    "name": "people",
                    "raw_table": "norm_people",
                    "norm_table": "norm_people",
                    "unique_id_col": "unique_id",
                }
            ],
            "blocking": [],
        }
    )
    client = _build_client(store)

    # No rules and no explicit block_columns -> auto-picks non-internal columns
    res = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "method": "arcs_rcnp", "k": 5, "max_block_size": 20},
    )
    assert res.status_code == 200
    assert res.json()["kept_pairs"] == 1

    # Invalid SQL blocking rule returns 400
    bad = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "rules": [{"id": "bad", "rule_sql": "1 = 1", "enabled": True}]},
    )
    assert bad.status_code == 400


def test_oasis_weight_only_pool_and_non_holdout_kpis(tmp_path: Path) -> None:
    store = ProjectStore.open_project(tmp_path / "oasis_mw_only", project_name="OASIS MW Only")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_people (unique_id VARCHAR, name VARCHAR)")
        con.executemany("INSERT INTO norm_people VALUES (?, ?)", [("1", "A"), ("2", "A")])
        con.execute("CREATE TABLE scored_mw_only (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        con.executemany("INSERT INTO scored_mw_only VALUES (?, ?, ?)", [("1", "2", 3.5)])
        con.execute("CREATE TABLE review_pool AS SELECT * FROM scored_mw_only")
        # Also test match_weight-only scored_src in compute_oasis_holdout_metrics
        decided = [{"clerical_match_score": 1.0, "found_by_blocking_rules": True, "match_weight": 3.5, "band_id": 0}]
        mw_res = compute_oasis_holdout_metrics(con, decided, [1.0], 0.0, scored_src='"scored_mw_only"')
        assert mw_res["oasis_population_size"] == 1.0
        mw_mismatch = compute_oasis_holdout_metrics(con, decided, [5.0], 0.0, scored_src='"scored_mw_only"')
        assert mw_mismatch["oasis_population_size"] == 5.0

    store.write_config(
        {
            "link_mode": "dedupe",
            "sources": [
                {
                    "name": "people",
                    "raw_table": "norm_people",
                    "norm_table": "norm_people",
                    "unique_id_col": "unique_id",
                }
            ],
            "blocking": [
                {"id": "b1", "rule_sql": "l.name = r.name", "enabled": True},
                {"id": "b_off", "rule_sql": "l.name = r.name", "enabled": False},
            ],
        }
    )
    now = datetime.now(UTC)
    with store.get_sqlite_session() as session:
        session.add(
            ModelVersion(version="v1", kind="em", settings_json={}, threshold_weight=0.0, applied=True, created_at=now)
        )
        session.add(LabelSet(id="ls_h", name="Active", kind="human", created_at=now))
        session.commit()

    client = _build_client(store)
    # Training mode KPIs without holdout have oasis_metrics=None
    kpi_res = client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "training"})
    assert kpi_res.status_code == 200
    assert kpi_res.json()["oasis_metrics"] is None

    # Review round over match_weight-only pool still computes oasis_metrics
    rr_res = client.post("/api/v1/review/rounds", json={"label_set_id": "ls_h", "sample_size": 1})
    assert rr_res.status_code == 200
    assert rr_res.json()["oasis_metrics"] is not None
    assert rr_res.json()["oasis_metrics"]["population_size"] == 1


def test_metablocking_preserves_substr_prefix_rules_and_ignores_disabled(tmp_path: Path) -> None:
    store = ProjectStore.open_project(tmp_path / "mb_substr", project_name="MB Substr")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_addr (unique_id VARCHAR, postcode VARCHAR, city VARCHAR)")
        # Records 1 and 2 share 3-char postcode prefix 'SW1' but differ in full postcode ('SW1A' vs 'SW1B')
        con.executemany(
            "INSERT INTO norm_addr VALUES (?, ?, ?)",
            [("1", "SW1A", "M"), ("2", "SW1B", "M"), ("3", "EC1A", "M"), ("4", "EC2A", "M"), ("5", "W1A", "M")],
        )
        rules = [
            {"id": "r_prefix", "rule_sql": "substr(l.postcode, 1, 3) = substr(r.postcode, 1, 3)", "enabled": True},
            {"id": "r_city", "rule_sql": "l.city = r.city", "enabled": True},
            {"id": "r_disabled", "rule_sql": "l.postcode = r.postcode", "enabled": False},
        ]
        bcols, passthrough = split_metablocking_rules(con, "norm_addr", rules)
        assert bcols == ["city"]
        assert passthrough == ["substr(l.postcode, 1, 3) = substr(r.postcode, 1, 3)"]

        bf = tmp_path / "blocked_substr.parquet"
        pq.write_table(pa.table({"unique_id_l": ["1", "3"], "unique_id_r": ["2", "4"]}), bf)
        apply_metablocking_to_blocked_files(
            con,
            {"addr": "norm_addr"},
            rules,
            [bf],
            uid_col="unique_id",
            link_type="dedupe_only",
            mode="arcs_rcnp",
            k=1,
            max_block_size=2,
        )
        kept = pq.read_table(bf).to_pylist()
        assert kept == [{"unique_id_l": "1", "unique_id_r": "2"}]

    store.write_config(
        {
            "link_mode": "dedupe",
            "sources": [
                {"name": "addr", "raw_table": "norm_addr", "norm_table": "norm_addr", "unique_id_col": "unique_id"}
            ],
            "blocking": [
                {"id": "r_prefix", "rule_sql": "substr(l.postcode, 1, 3) = substr(r.postcode, 1, 3)", "enabled": True},
                {"id": "r_city", "rule_sql": "l.city = r.city", "enabled": True},
            ],
        }
    )
    client = _build_client(store)
    res = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "method": "arcs_rcnp", "k": 1, "max_block_size": 2},
    )
    assert res.status_code == 200
    assert res.json()["kept_pairs"] == 1
    # Preview must not mutate SQLite BlockingCache (Should-Fix #5)
    with store.get_sqlite_session() as session:
        assert list(session.scalars(select(BlockingCache))) == []


def test_metablocking_multisource_differing_schemas_and_existing_source_dataset(tmp_path: Path) -> None:
    store = ProjectStore.open_project(tmp_path / "mb_diff_schema", project_name="MB Diff Schema")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_a (unique_id VARCHAR, surname VARCHAR, extra_a VARCHAR, source_dataset VARCHAR)")
        con.execute("CREATE TABLE norm_b (surname VARCHAR, unique_id VARCHAR, extra_b INT)")
        con.executemany(
            "INSERT INTO norm_a VALUES (?, ?, ?, ?)", [("a1", "Smith", "foo", "old_a"), ("a2", "Jones", "bar", "old_a")]
        )
        con.executemany("INSERT INTO norm_b VALUES (?, ?, ?)", [("Smith", "b1", 42), ("Brown", "b2", 99)])
        bf = tmp_path / "blocked_ms_diff.parquet"
        pq.write_table(
            pa.table(
                {
                    "source_dataset_l": ["a", "a"],
                    "unique_id_l": ["a1", "a2"],
                    "source_dataset_r": ["b", "b"],
                    "unique_id_r": ["b1", "b2"],
                }
            ),
            bf,
        )
        apply_metablocking_to_blocked_files(
            con,
            {"a": "norm_a", "b": "norm_b"},
            ["l.surname = r.surname"],
            [bf],
            uid_col="unique_id",
            link_type="link_only",
            mode="arcs_rcnp",
            k=5,
            max_block_size=20,
        )
        assert pq.read_metadata(bf).num_rows == 1

    store.write_config(
        {
            "link_mode": "link_only",
            "sources": [
                {"name": "a", "raw_table": "norm_a", "norm_table": "norm_a", "unique_id_col": "unique_id"},
                {"name": "b", "raw_table": "norm_b", "norm_table": "norm_b", "unique_id_col": "unique_id"},
            ],
            "blocking": [{"id": "r1", "rule_sql": "l.surname = r.surname", "enabled": True}],
        }
    )
    client = _build_client(store)
    res = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "method": "arcs_rcnp", "k": 5, "max_block_size": 20},
    )
    assert res.status_code == 200
    assert res.json()["kept_pairs"] == 1


def test_metablocking_config_get_put_and_holdout_hash_alignment(tmp_path: Path) -> None:
    store = ProjectStore.open_project(tmp_path / "mb_cfg", project_name="MB Cfg")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_people (unique_id VARCHAR, surname VARCHAR)")
        con.executemany("INSERT INTO norm_people VALUES (?, ?)", [("1", "Alpha"), ("2", "Alpha")])
    store.write_config(
        {
            "link_mode": "dedupe",
            "sources": [
                {
                    "name": "people",
                    "raw_table": "norm_people",
                    "norm_table": "norm_people",
                    "unique_id_col": "unique_id",
                }
            ],
            "blocking": [{"id": "r1", "rule_sql": "l.surname = r.surname", "enabled": True}],
        }
    )
    client = _build_client(store)
    r_get0 = client.get("/api/v1/blocking/metablocking")
    assert r_get0.status_code == 200
    assert MetablockingConfig.model_validate(r_get0.json()).enabled is False

    r_put = client.put(
        "/api/v1/blocking/metablocking", json={"enabled": True, "method": "arcs_rcnp", "k": 7, "max_block_size": 150}
    )
    assert r_put.status_code == 200
    assert r_put.json()["enabled"] is True
    assert r_put.json()["k"] == 7
    assert store.read_config()["metablocking"]["k"] == 7

    r_get1 = client.get("/api/v1/blocking/metablocking")
    assert r_get1.status_code == 200
    assert r_get1.json()["max_block_size"] == 150

    # Holdout discovery hash matches predict metablocking hash (Must-Fix #2)
    cfg = store.read_config()
    mv = ModelVersion(
        version="v1",
        kind="em",
        settings_json={"link_type": "dedupe_only"},
        threshold_weight=0.0,
        applied=True,
        created_at=datetime.now(UTC),
    )
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        expected_hash = compute_blocking_hash(
            con, {"people": "norm_people"}, cfg["blocking"], link_type="dedupe_only", metablocking=cfg["metablocking"]
        )
        ho_hash, _, _ = discover_holdout_pair_files(con, store, mv, cfg)
        assert ho_hash == expected_hash

        # NaN match_weight must never map to probability 1.0 (Should-Fix #6)
        nan_res = compute_oasis_holdout_metrics(
            con,
            [
                {
                    "clerical_match_score": 0.0,
                    "found_by_blocking_rules": True,
                    "match_weight": float("nan"),
                    "band_id": 0,
                }
            ],
            [10.0],
            0.0,
        )
        assert nan_res["oasis_tp"] == 0.0
        assert nan_res["oasis_fp"] == 0.0


def test_metablocking_filter_sql_uses_hash_join_no_blockwise_nl(tmp_path: Path) -> None:
    bf_single = tmp_path / "blocked_single.parquet"
    pq.write_table(pa.table({"unique_id_l": ["1", "2"], "unique_id_r": ["2", "3"]}), bf_single)
    bf_multi = tmp_path / "blocked_multi.parquet"
    pq.write_table(
        pa.table({"source_dataset_l": ["a"], "unique_id_l": ["1"], "source_dataset_r": ["b"], "unique_id_r": ["2"]}),
        bf_multi,
    )

    with contextlib.closing(duckdb.connect(":memory:")) as con:
        con.execute("CREATE TEMP TABLE mb_s (unique_id_l VARCHAR, unique_id_r VARCHAR)")
        con.execute("INSERT INTO mb_s VALUES ('1', '2')")
        q_s = build_metablocking_filter_sql(
            bf_single, "mb_s", ["unique_id_l", "unique_id_r"], preferred_uid="unique_id", has_src=False
        )
        plan_s = "\n".join(str(r[1]) for r in con.execute(f"EXPLAIN {q_s}").fetchall())
        assert "HASH_JOIN" in plan_s
        assert "BLOCKWISE_NL_JOIN" not in plan_s

        con.execute(
            "CREATE TEMP TABLE mb_m (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR)"
        )
        con.execute("INSERT INTO mb_m VALUES ('a', '1', 'b', '2')")
        q_m = build_metablocking_filter_sql(
            bf_multi,
            "mb_m",
            ["source_dataset_l", "unique_id_l", "source_dataset_r", "unique_id_r"],
            preferred_uid="unique_id",
            has_src=True,
        )
        plan_m = "\n".join(str(r[1]) for r in con.execute(f"EXPLAIN {q_m}").fetchall())
        assert "HASH_JOIN" in plan_m
        assert "BLOCKWISE_NL_JOIN" not in plan_m


def test_metablocking_preserves_array_explode_partial_overlap_and_validates_bounds(tmp_path: Path) -> None:
    store = ProjectStore.open_project(tmp_path / "mb_arr", project_name="MB Array")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_tags (unique_id VARCHAR, tags VARCHAR[])")
        con.executemany(
            "INSERT INTO norm_tags VALUES (?, ?)", [("1", ["a", "b"]), ("2", ["b", "c"]), ("3", ["x", "y"])]
        )
        rules = [
            {
                "id": "r_tags",
                "rule_sql": "len(array_intersect(l.tags, r.tags)) >= 1",
                "enabled": True,
                "arrays_to_explode": ["tags"],
            }
        ]
        bf = tmp_path / "blocked_tags.parquet"
        pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"]}), bf)
        apply_metablocking_to_blocked_files(
            con,
            {"t": "norm_tags"},
            rules,
            [bf],
            uid_col="unique_id",
            link_type="dedupe_only",
            mode="arcs_rcnp",
            k=1,
            max_block_size=10,
        )
        assert pq.read_table(bf).to_pylist() == [{"unique_id_l": "1", "unique_id_r": "2"}]

    store.write_config(
        {
            "link_mode": "dedupe",
            "sources": [
                {"name": "t", "raw_table": "norm_tags", "norm_table": "norm_tags", "unique_id_col": "unique_id"}
            ],
            "blocking": [
                {
                    "id": "r_tags",
                    "rule_sql": "len(array_intersect(l.tags, r.tags)) >= 1",
                    "enabled": True,
                    "arrays_to_explode": ["tags"],
                }
            ],
        }
    )
    client = _build_client(store)
    res_arr = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "method": "arcs_rcnp", "k": 1, "max_block_size": 10},
    )
    assert res_arr.status_code == 200
    assert res_arr.json()["kept_pairs"] == res_arr.json()["raw_pairs"] == 1

    # Explicit unknown block_columns rejected with 422 (Should-Fix #5)
    res_bad = client.post(
        "/api/v1/blocking/metablocking/preview", json={"enabled": True, "block_columns": ["nonexistent_col"]}
    )
    assert res_bad.status_code == 422

    # MetablockingConfig upper bounds match MetablockingPreviewRequest (Should-Fix #7)
    with pytest.raises(ValidationError):
        MetablockingConfig(enabled=True, k=501)
    with pytest.raises(ValidationError):
        MetablockingConfig(enabled=True, max_block_size=50_001)


def test_f082_primary_unfloored_holdout_eval_preserves_oasis_population_size(tmp_path: Path) -> None:
    """Verify F-082: primary unfloored Linker holdout evaluation passes scored_src on both fresh and cached calls."""
    from fused_engine.api.routers.dashboard_holdout_context import HoldoutEvalContext
    from fused_engine.api.routers.dashboard_holdout_eval import compute_holdout_evaluation

    with ProjectStore.open_project(tmp_path / "f082_oasis", project_name="F082 OASIS") as store:
        con = store.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_people (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_people VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones'), (4, 'Jones')"
        )
        pop_rows = [(i, i + 1000, 0.85 if i % 2 == 0 else 0.15, 2.5 if i % 2 == 0 else -2.5) for i in range(1, 501)]
        con.execute(
            "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_probability DOUBLE, match_weight DOUBLE)"
        )
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?)", pop_rows)
        cfg = {
            "link_mode": "dedupe_only",
            "sources": [{"name": "people", "norm_table": "norm_people", "unique_id_col": "unique_id"}],
            "blocking": [{"id": "b1", "rule_sql": "l.surname = r.surname", "enabled": True}],
        }
        store.write_config(cfg)
        settings = {
            "link_type": "dedupe_only",
            "unique_id_column_name": "unique_id",
            "blocking_rules_to_generate_predictions": ["l.surname = r.surname"],
            "comparisons": [
                {
                    "output_column_name": "surname",
                    "comparison_levels": [
                        {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
                        {"sql_condition": '"surname_l" = "surname_r"', "m_probability": 0.9, "u_probability": 0.1},
                        {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                    ],
                }
            ],
        }
        mv = ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json=settings)
        ho_ctx = HoldoutEvalContext(
            label_set_id="ls_ho_f082",
            round_id="rr_ho_f082",
            rows=[("1", "2", 1.0, "people", "people"), ("3", "4", 0.0, "people", "people")],
            unsure_rows=[],
            band_populations=[250.0, 0.0, 0.0, 250.0],
            pair_band_ci={"people:::1:::people:::2": 3, "people:::3:::people:::4": 0},
            cutpoints=[-4.0, 0.0, 4.0],
            n_unsure=0,
        )
        _, fresh_metrics, _, _ = compute_holdout_evaluation(con, store, mv, cfg, ho_ctx, threshold_w=0.0)
        _, cached_metrics, _, _ = compute_holdout_evaluation(con, store, mv, cfg, ho_ctx, threshold_w=0.0)
        assert fresh_metrics["oasis_population_size"] == pytest.approx(500.0)
        assert cached_metrics["oasis_population_size"] == pytest.approx(500.0)
        assert fresh_metrics["oasis_sample_size"] == pytest.approx(2.0)


def test_f003_metablocking_preview_multisource_distinct_unique_id_cols(tmp_path: Path) -> None:
    """Verify F-003: POST /blocking/metablocking/preview preserves secondary-source rows when unique_id_col names differ."""
    with ProjectStore.open_project(tmp_path / "f003_mb_uid", project_name="F003 MB UID") as store:
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            con.execute(
                "CREATE TABLE norm_crm (id_a VARCHAR, surname VARCHAR); INSERT INTO norm_crm VALUES ('a1', 'Smith'), ('a2', 'Jones'), ('a3', 'Smith')"
            )
            con.execute(
                "CREATE TABLE norm_erp (id_b VARCHAR, surname VARCHAR); INSERT INTO norm_erp VALUES ('b1', 'Smith'), ('b2', 'Jones')"
            )
        store.write_config(
            {
                "link_mode": "link_only",
                "sources": [
                    {"name": "crm", "raw_table": "norm_crm", "norm_table": "norm_crm", "unique_id_col": "id_a"},
                    {"name": "erp", "raw_table": "norm_erp", "norm_table": "norm_erp", "unique_id_col": "id_b"},
                ],
                "blocking": [{"id": "b_sn", "rule_sql": "l.surname = r.surname", "enabled": True}],
            }
        )
        client = _build_client(store)
        res = client.post(
            "/api/v1/blocking/metablocking/preview",
            json={"enabled": True, "method": "arcs_rcnp", "k": 5, "max_block_size": 100},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["raw_pairs"] == 3
        assert body["kept_pairs"] == 3
        assert body["edge_reduction_pct"] == pytest.approx(0.0)


def test_f116_f099_f078_multisource_join_key_metablocking_presym_and_no_select_star(tmp_path: Path) -> None:
    """Verify F-116 (Splink 5 join_key_l/r multi-source filtering), F-099 (single pre-symmetrization across chunks), and F-078 (no SELECT *)."""
    import sqlglot
    from sqlglot import exp

    from fused_engine.splink_layer.predict import compute_blocked_pairs_for_chunk, create_splink_linker

    with contextlib.closing(duckdb.connect(":memory:")) as con:
        con.execute(
            "CREATE TABLE t_a AS SELECT 1 AS unique_id, 'Alice' AS surname UNION ALL SELECT 2, 'Alice' UNION ALL SELECT 3, 'Bob'"
        )
        con.execute("CREATE TABLE t_b AS SELECT 10 AS unique_id, 'Alice' AS surname UNION ALL SELECT 20, 'Bob'")
        for lt, expected_min_rows in (("link_only", 2), ("link_and_dedupe", 3)):
            s = {
                "link_type": lt,
                "unique_id_column_name": "unique_id",
                "blocking_rules_to_generate_predictions": ["l.surname = r.surname"],
                "comparisons": [
                    {
                        "output_column_name": "surname",
                        "comparison_levels": [
                            {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
                            {"sql_condition": '"surname_l" = "surname_r"', "m_probability": 0.9, "u_probability": 0.1},
                            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                        ],
                    }
                ],
            }
            lnk = create_splink_linker(
                con, {"src_a": "t_a", "src_b": "t_b"}, s, temp_dir=tmp_path / f"tmp_{lt}", validate_settings=False
            )
            bf1 = tmp_path / f"blocked_{lt}_1.parquet"
            bf2 = tmp_path / f"blocked_{lt}_2.parquet"
            compute_blocked_pairs_for_chunk(lnk, (1, 1), (1, 1), bf1)
            pq.write_table(pq.read_table(bf1), bf2)
            assert set(pq.read_schema(bf1).names) >= {"join_key_l", "join_key_r"}
            out_dir = tmp_path / f"out_{lt}"
            pruned = apply_metablocking_to_blocked_files(
                con,
                {"src_a": "t_a", "src_b": "t_b"},
                ["l.surname = r.surname"],
                [bf1, bf2],
                uid_col="unique_id",
                link_type=lt,
                mode="arcs_rcnp",
                k=5,
                max_block_size=100,
                output_dir=out_dir,
            )
            assert len(pruned) == 2
            assert pq.read_metadata(pruned[0]).num_rows >= expected_min_rows
            assert pq.read_metadata(pruned[1]).num_rows == pq.read_metadata(pruned[0]).num_rows

        # F-078 + F-099: explicit projection (no exp.Star) and symmetrized=True omits WITH/UNION CTE
        bf_jk = tmp_path / "blocked_link_only_1.parquet"
        for cols, has_src in (
            (["unique_id_l", "unique_id_r"], False),
            (["source_dataset_l", "unique_id_l", "source_dataset_r", "unique_id_r"], True),
            (["match_key", "join_key_l", "join_key_r"], True),
        ):
            for sym in (False, True):
                q = build_metablocking_filter_sql(
                    bf_jk, "mb_tbl", cols, preferred_uid="unique_id", has_src=has_src, symmetrized=sym
                )
                parsed = sqlglot.parse_one(q, read="duckdb")
                assert list(parsed.find_all(exp.Star)) == []
                assert ("UNION" in q) is (not sym)


def test_parquet_spilled_semi_join_handles_reversed_pairs_and_cleans_temp(tmp_path: Path) -> None:
    """Verify output_dir runs spill mb pairs to temporary Parquet, keep reversed (r, l) pairs via SEMI JOIN, and unlink temp files."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE t_ss (unique_id VARCHAR, surname VARCHAR, zip VARCHAR)")
        con.executemany(
            "INSERT INTO t_ss VALUES (?, ?, ?)",
            [("1", "Ada", "Z1"), ("2", "Ada", "Z1"), ("3", "Bob", "Z9"), ("4", "Bob", "Z9")],
        )
        bf_ss = tmp_path / "chunk_ss.parquet"
        # Reversed ("2", "1") must match canonical ("1", "2") cleanly without 2x UNION TEMP TABLE
        pq.write_table(pa.table({"unique_id_l": ["2", "9"], "unique_id_r": ["1", "3"]}), bf_ss)
        out_ss = tmp_path / "out_ss"
        pruned_ss = apply_metablocking_to_blocked_files(
            con,
            {"p": "t_ss"},
            ["l.surname = r.surname AND l.zip = r.zip"],
            [bf_ss],
            uid_col="unique_id",
            link_type="dedupe_only",
            output_dir=out_ss,
        )
        assert pq.read_table(pruned_ss[0]).to_pylist() == [{"unique_id_l": "2", "unique_id_r": "1"}]
        assert list(out_ss.glob("._fuse_mb_*.parquet")) == []

        # Multi-source src_uid mode with reversed (src_b, 2, src_a, 1) pair + nested new/existing output_dir + in-place temp cleanup
        con.execute("CREATE TABLE t_ms_a (unique_id VARCHAR, surname VARCHAR)")
        con.execute("CREATE TABLE t_ms_b (unique_id VARCHAR, surname VARCHAR)")
        con.executemany("INSERT INTO t_ms_a VALUES (?, ?)", [("1", "Ada"), ("3", "Bob")])
        con.executemany("INSERT INTO t_ms_b VALUES (?, ?)", [("2", "Ada"), ("4", "Zed")])
        bf_ms = tmp_path / "chunk_ms.parquet"
        pq.write_table(
            pa.table(
                {
                    "source_dataset_l": ["src_b", "src_a"],
                    "unique_id_l": ["2", "3"],
                    "source_dataset_r": ["src_a", "src_b"],
                    "unique_id_r": ["1", "4"],
                }
            ),
            bf_ms,
        )
        nested_out = tmp_path / "nested_a" / "nested_b" / "out_ms"
        for _ in range(2):  # 1st creates parents, 2nd requires exist_ok=True
            pruned_ms = apply_metablocking_to_blocked_files(
                con,
                {"src_a": "t_ms_a", "src_b": "t_ms_b"},
                ["l.surname = r.surname"],
                [bf_ms],
                uid_col="unique_id",
                link_type="link_only",
                output_dir=nested_out,
            )
            assert pq.read_table(pruned_ms[0]).to_pylist() == [
                {"source_dataset_l": "src_b", "unique_id_l": "2", "source_dataset_r": "src_a", "unique_id_r": "1"}
            ]
        # In-place output_dir=None drops temporary _fuse_mb_* table cleanly
        bf_inplace = tmp_path / "chunk_ms_inplace.parquet"
        pq.write_table(pq.read_table(bf_ms), bf_inplace)
        apply_metablocking_to_blocked_files(
            con,
            {"src_a": "t_ms_a", "src_b": "t_ms_b"},
            ["l.surname = r.surname"],
            [bf_inplace],
            uid_col="unique_id",
            link_type="link_only",
            output_dir=None,
        )
        temp_tbls = [r[0] for r in con.execute("SELECT table_name FROM duckdb_tables() WHERE temporary").fetchall()]
        assert not any(t.startswith("_fuse_mb_") for t in temp_tbls)
    finally:
        con.close()


def test_pr43_27_apply_metablocking_accepts_link_alias(tmp_path: Path) -> None:
    """PR43-27: apply_metablocking_to_blocked_files with link_type='link' must canonicalize to link_only, not dedupe_only."""
    with contextlib.closing(duckdb.connect(":memory:")) as con:
        con.execute("CREATE TABLE t1 (unique_id VARCHAR, surname VARCHAR)")
        con.execute("CREATE TABLE t2 (unique_id VARCHAR, surname VARCHAR)")
        con.executemany("INSERT INTO t1 VALUES (?, ?)", [("1", "Smith"), ("2", "Jones")])
        con.executemany("INSERT INTO t2 VALUES (?, ?)", [("1", "Smith"), ("3", "Brown")])
        bf = tmp_path / "blocked_link_alias.parquet"
        pq.write_table(
            pa.table(
                {"source_dataset_l": ["s1"], "unique_id_l": ["1"], "source_dataset_r": ["s2"], "unique_id_r": ["1"]}
            ),
            bf,
        )
        apply_metablocking_to_blocked_files(
            con,
            {"s1": "t1", "s2": "t2"},
            ["l.surname = r.surname"],
            [bf],
            uid_col="unique_id",
            link_type="link",
            mode="arcs_rcnp",
            k=5,
            max_block_size=100,
        )
        assert pq.read_metadata(bf).num_rows == 1


def test_pr43_63_metablocking_custom_source_dataset_column_without_join_key(tmp_path: Path) -> None:
    """PR43-63: Custom source_dataset_column_name without join_key_l/r must preserve source-qualified matching."""
    with contextlib.closing(duckdb.connect(":memory:")) as con:
        con.execute("CREATE TABLE ta (unique_id VARCHAR, surname VARCHAR)")
        con.execute("CREATE TABLE tb (unique_id VARCHAR, surname VARCHAR)")
        # Colliding UIDs ('1', '2') across two sources; ONLY (src_a:1, src_b:2) shares surname 'Smith'.
        con.executemany("INSERT INTO ta VALUES (?, ?)", [("1", "Smith"), ("2", "Alpha")])
        con.executemany("INSERT INTO tb VALUES (?, ?)", [("1", "Beta"), ("2", "Smith")])
        bf = tmp_path / "blocked_custom_src.parquet"
        pq.write_table(
            pa.table(
                {
                    "src_name_l": ["src_a", "src_a"],
                    "unique_id_l": ["1", "2"],
                    "src_name_r": ["src_b", "src_b"],
                    "unique_id_r": ["2", "1"],
                }
            ),
            bf,
        )
        apply_metablocking_to_blocked_files(
            con,
            {"src_a": "ta", "src_b": "tb"},
            ["l.surname = r.surname"],
            [bf],
            uid_col="unique_id",
            link_type="link_only",
            mode="arcs_rcnp",
            k=5,
            max_block_size=100,
            source_dataset_col="src_name",
        )
        rows = pq.read_table(bf).to_pylist()
        assert rows == [{"src_name_l": "src_a", "unique_id_l": "1", "src_name_r": "src_b", "unique_id_r": "2"}]

        # Also verify auto-detection without explicit source_dataset_col
        bf2 = tmp_path / "blocked_custom_src_auto.parquet"
        pq.write_table(
            pa.table(
                {
                    "src_name_l": ["src_a", "src_a"],
                    "unique_id_l": ["1", "2"],
                    "src_name_r": ["src_b", "src_b"],
                    "unique_id_r": ["2", "1"],
                }
            ),
            bf2,
        )
        apply_metablocking_to_blocked_files(
            con,
            {"src_a": "ta", "src_b": "tb"},
            ["l.surname = r.surname"],
            [bf2],
            uid_col="unique_id",
            link_type="link_only",
            mode="arcs_rcnp",
            k=5,
            max_block_size=100,
        )
        assert pq.read_table(bf2).to_pylist() == [
            {"src_name_l": "src_a", "unique_id_l": "1", "src_name_r": "src_b", "unique_id_r": "2"}
        ]


def test_pr43_85_dedupe_only_multitable_metablocking_preview_consistent_raw_and_kept(tmp_path: Path) -> None:
    """PR43-85: dedupe_only preview with 2+ configured tables must scope kept_pairs to table 0 just like raw_pairs."""
    store = ProjectStore.open_project(tmp_path / "mb_pr43_85", project_name="PR43-85")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_t1 (unique_id VARCHAR, blk VARCHAR, tight VARCHAR)")
        con.execute("CREATE TABLE norm_t2 (unique_id VARCHAR, blk VARCHAR, tight VARCHAR)")
        # Table 1: 10 rows sharing blk='B' (45 raw pairs), 2 sharing tight='T' -> max_block_size=4 keeps 1 pair (97.78% reduction)
        t1_rows = [("1", "B", "T"), ("2", "B", "T"), *[(str(i), "B", f"U{i}") for i in range(3, 11)]]
        # Table 2: 20 rows in small blocks (50+ kept pairs) that must NOT leak into dedupe_only preview
        t2_rows = [(str(i), f"S{i // 3}", f"K{i // 3}") for i in range(1, 31)]
        con.executemany("INSERT INTO norm_t1 VALUES (?, ?, ?)", t1_rows)
        con.executemany("INSERT INTO norm_t2 VALUES (?, ?, ?)", t2_rows)
    store.write_config(
        {
            "link_mode": "dedupe_only",
            "sources": [
                {"name": "t1", "raw_table": "norm_t1", "norm_table": "norm_t1", "unique_id_col": "unique_id"},
                {"name": "t2", "raw_table": "norm_t2", "norm_table": "norm_t2", "unique_id_col": "unique_id"},
            ],
            "blocking": [
                {"id": "r1", "rule_sql": "l.blk = r.blk", "enabled": True},
                {"id": "r2", "rule_sql": "l.tight = r.tight", "enabled": True},
            ],
        }
    )
    client = _build_client(store)
    res = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "method": "arcs_rcnp", "k": 2, "max_block_size": 4},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["raw_pairs"] == 45
    assert body["kept_pairs"] == 1
    assert body["edge_reduction_pct"] == pytest.approx(round((1.0 - 1 / 45) * 100.0, 2))

    # Route call when multi-table input_tables are resolved under dedupe_only must also stay scoped to table 0
    from unittest.mock import patch

    with patch(
        "fused_engine.api.routers.blocking.resolve_input_tables", return_value={"t1": "norm_t1", "t2": "norm_t2"}
    ):
        res_multi = client.post(
            "/api/v1/blocking/metablocking/preview",
            json={"enabled": True, "method": "arcs_rcnp", "k": 2, "max_block_size": 4},
        )
    assert res_multi.status_code == 200
    multi_body = res_multi.json()
    assert multi_body["raw_pairs"] == 45
    assert multi_body["kept_pairs"] == 1
    assert multi_body["edge_reduction_pct"] == pytest.approx(round((1.0 - 1 / 45) * 100.0, 2))


def test_pr43_126_estimate_suggestion_pairs_single_table_link_only_returns_zero() -> None:
    """PR43-126: estimate_suggestion_pairs on a single table with link_type='link_only' must return 0, not within-table pairs."""
    from fused_engine.api.routers.blocking.metablocking import estimate_suggestion_pairs

    with contextlib.closing(duckdb.connect(":memory:")) as con:
        con.execute("CREATE TABLE solo AS SELECT i AS unique_id, 'SAME' AS k FROM range(1, 11) t(i)")
        est = estimate_suggestion_pairs(con, ["solo"], ["k"], "link_only", [{"k": "k", "unique_id": "unique_id"}])
        assert est == 0
        est_alias = estimate_suggestion_pairs(con, ["solo"], ["k"], "link", [{"k": "k", "unique_id": "unique_id"}])
        assert est_alias == 0

        # 3-table link_only verifies len(tbls) < 2 does not reject 3 tables (e.g. != 2 mutant)
        con.execute("CREATE TABLE t_two AS SELECT i AS unique_id, 'SAME' AS k FROM range(1, 3) t(i)")
        con.execute("CREATE TABLE t_three AS SELECT i AS unique_id, 'SAME' AS k FROM range(1, 2) t(i)")
        est_3 = estimate_suggestion_pairs(
            con, ["solo", "t_two", "t_three"], ["k"], "link_only", [{"k": "k"}, {"k": "k"}, {"k": "k"}]
        )
        assert est_3 == 10 * 2 + 10 * 1 + 2 * 1


def test_metablocking_preview_link_and_dedupe_exact_rules_fallback_and_zero_pairs(tmp_path: Path) -> None:
    """Cover link_and_dedupe 2-source preview, exact-only rules, fallback [:2]/__ skip, explicit block_columns override, zero-pair reduction, and temp cleanup."""
    store = ProjectStore.open_project(tmp_path / "mb_cov", project_name="MB Cov")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute(
            "CREATE TABLE norm_a (unique_id VARCHAR, __internal VARCHAR, c1 VARCHAR, c2 VARCHAR, c3 VARCHAR, postcode VARCHAR)"
        )
        con.execute(
            "CREATE TABLE norm_b (unique_id VARCHAR, __internal VARCHAR, c1 VARCHAR, c2 VARCHAR, c3 VARCHAR, postcode VARCHAR)"
        )
        con.executemany(
            "INSERT INTO norm_a VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("a1", "x", "K1", "M", "Z", "SW1A"),
                ("a2", "x", "K1", "M", "Z", "SW1B"),
                ("a3", "x", "U1", "M", "Z", "EC1A"),
                ("a4", "x", "U2", "M", "Z", "EC2A"),
            ],
        )
        con.executemany(
            "INSERT INTO norm_b VALUES (?, ?, ?, ?, ?, ?)",
            [("b1", "y", "K1", "M", "Z", "SW1C"), ("b2", "y", "U3", "M", "Z", "W1A")],
        )

    # 1) link_and_dedupe multi-source includes within-source (a1,a2) and cross-source (a1,b1), (a2,b1) = 3 pairs
    # Also spy on drop_rel to verify both mb_tbl and temp_view are explicitly dropped in finally
    from unittest.mock import patch

    from fused_engine.sqlutil import drop_rel as real_drop_rel

    store.write_config(
        {
            "link_mode": "link_and_dedupe",
            "sources": [
                {"name": "a", "raw_table": "norm_a", "norm_table": "norm_a", "unique_id_col": "unique_id"},
                {"name": "b", "raw_table": "norm_b", "norm_table": "norm_b", "unique_id_col": "unique_id"},
            ],
            "blocking": [{"id": "r_c1", "rule_sql": "l.c1 = r.c1", "enabled": True}],
        }
    )
    client = _build_client(store)
    with patch("fused_engine.api.routers.blocking.metablocking.drop_rel", side_effect=real_drop_rel) as spy_drop:
        res_ld = client.post(
            "/api/v1/blocking/metablocking/preview",
            json={"enabled": True, "method": "arcs_rcnp", "k": 5, "max_block_size": 20},
        )
    assert res_ld.status_code == 200
    assert res_ld.json()["raw_pairs"] == 3
    assert res_ld.json()["kept_pairs"] == 3
    dropped_names = [c.args[1] for c in spy_drop.call_args_list]
    assert len(dropped_names) == 2
    assert any(n.startswith("_fuse_mb_prev_") for n in dropped_names)
    assert any(n.startswith("_fuse_mb_") and not n.startswith("_fuse_mb_prev_") for n in dropped_names)

    # 2) Only exact_rules (block_cols=[]) with substr prefix rule
    res_exact_only = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={
            "enabled": True,
            "method": "arcs_rcnp",
            "k": 5,
            "max_block_size": 20,
            "rules": [
                {"id": "r_pref", "rule_sql": "substr(l.postcode, 1, 3) = substr(r.postcode, 1, 3)", "enabled": True}
            ],
        },
    )
    assert res_exact_only.status_code == 200
    assert res_exact_only.json()["raw_pairs"] == 3
    assert res_exact_only.json()["kept_pairs"] == 3

    # 3) Explicit block_columns overrides config rules (even array_explode rules in config)
    store.write_config(
        {
            **store.read_config(),
            "blocking": [{"id": "r_arr", "rule_sql": "l.c1 = r.c1", "enabled": True, "arrays_to_explode": ["c1"]}],
        }
    )
    res_exp_override = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "method": "arcs_rcnp", "k": 1, "max_block_size": 2, "block_columns": ["c2"]},
    )
    assert res_exp_override.status_code == 200
    assert res_exp_override.json()["raw_pairs"] == 15
    assert res_exp_override.json()["kept_pairs"] == 0
    assert res_exp_override.json()["edge_reduction_pct"] == 100.0

    # 4) Fallback columns (no rules, no block_columns) skips __internal and slices [:2] (distinct counts for [:1], [:2], [:3])
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_fb (unique_id VARCHAR, __internal VARCHAR, c1 VARCHAR, c2 VARCHAR, c3 VARCHAR)")
        con.executemany(
            "INSERT INTO norm_fb VALUES (?, ?, ?, ?, ?)",
            [
                ("1", "x", "K1", "M", "Z"),
                ("2", "x", "K2", "M", "Z"),
                ("3", "x", "K3", "N1", "Z"),
                ("4", "x", "K4", "N2", "Z"),
            ],
        )
    store.write_config(
        {
            "link_mode": "dedupe_only",
            "sources": [{"name": "fb", "raw_table": "norm_fb", "norm_table": "norm_fb", "unique_id_col": "unique_id"}],
            "blocking": [],
        }
    )
    res_fb = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "method": "arcs_rcnp", "k": 5, "max_block_size": 50},
    )
    assert res_fb.status_code == 200
    assert res_fb.json()["raw_pairs"] == 1
    assert res_fb.json()["kept_pairs"] == 1

    # 5) Zero matching pairs (eff_raw == 0) returns edge_reduction_pct == 0.0 without division by zero
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_disjoint (unique_id VARCHAR, c1 VARCHAR)")
        con.executemany("INSERT INTO norm_disjoint VALUES (?, ?)", [("1", "A"), ("2", "B")])
    store.write_config(
        {
            "link_mode": "dedupe_only",
            "sources": [
                {
                    "name": "disjoint",
                    "raw_table": "norm_disjoint",
                    "norm_table": "norm_disjoint",
                    "unique_id_col": "unique_id",
                }
            ],
            "blocking": [{"id": "r_d", "rule_sql": "l.c1 = r.c1", "enabled": True}],
        }
    )
    res_zero = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "method": "arcs_rcnp", "k": 5, "max_block_size": 10},
    )
    assert res_zero.status_code == 200
    assert res_zero.json()["raw_pairs"] == 0
    assert res_zero.json()["kept_pairs"] == 0
    assert res_zero.json()["edge_reduction_pct"] == 0.0


def test_metablocking_preview_two_rules_cumulative_and_single_pair_reduction(tmp_path: Path) -> None:
    """Cover cnt_res[-1].cumulative_pair_count with >1 rule and eff_raw == 1 with 100% reduction (eff_raw > 0 vs > 1)."""
    store = ProjectStore.open_project(tmp_path / "mb_two_rules", project_name="MB Two Rules")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_p (unique_id VARCHAR, k1 VARCHAR, k2 VARCHAR)")
        con.executemany(
            "INSERT INTO norm_p VALUES (?, ?, ?)", [("1", "A", "X"), ("2", "A", "Y"), ("3", "B", "Z"), ("4", "C", "Z")]
        )
    store.write_config(
        {
            "link_mode": "dedupe_only",
            "sources": [{"name": "p", "raw_table": "norm_p", "norm_table": "norm_p", "unique_id_col": "unique_id"}],
            "blocking": [
                {"id": "r1", "rule_sql": "l.k1 = r.k1", "enabled": True},
                {"id": "r2", "rule_sql": "l.k2 = r.k2", "enabled": True},
            ],
        }
    )
    client = _build_client(store)
    res_two = client.post(
        "/api/v1/blocking/metablocking/preview",
        json={"enabled": True, "method": "arcs_rcnp", "k": 5, "max_block_size": 10},
    )
    assert res_two.status_code == 200
    assert res_two.json()["raw_pairs"] == 2
    assert res_two.json()["kept_pairs"] == 2

    # Empty count_comparisons_with_records result verifies raw_pairs = 0 fallback and default seed=42 stability
    from unittest.mock import patch

    with patch(
        "fused_engine.api.routers.blocking.metablocking.count_comparisons_with_records", return_value=([], [], {}, 1.0)
    ):
        res_empty_cnt = client.post(
            "/api/v1/blocking/metablocking/preview",
            json={"enabled": False, "method": "arcs_rcnp", "k": 5, "max_block_size": 10},
        )
    assert res_empty_cnt.status_code == 200
    assert res_empty_cnt.json()["raw_pairs"] == 0

    # Verify default seed=42 stability on sampled estimate_suggestion_pairs
    from fused_engine.api.routers.blocking.metablocking import estimate_suggestion_pairs

    with contextlib.closing(duckdb.connect(":memory:")) as con:
        con.execute("CREATE TABLE t_seed AS SELECT i AS unique_id, 'Same' AS k FROM range(1, 201) t(i)")
        with patch("fused_engine.api.routers.blocking.count_table_rows", return_value=1_000_001):
            est_def = estimate_suggestion_pairs(con, ["t_seed"], ["k"], "dedupe_only", [{"k": "k"}])
            est_42 = estimate_suggestion_pairs(con, ["t_seed"], ["k"], "dedupe_only", [{"k": "k"}], seed=42)
        assert est_def == est_42 == 14_400
