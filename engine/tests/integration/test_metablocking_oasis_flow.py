"""End-to-end DuckDB/Splink integration test: block -> metablock -> predict -> OASIS sample."""

from __future__ import annotations

import contextlib
import math
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import duckdb
import pyarrow.parquet as pq
import pytest

from fused_engine.blocking import extract_metablocking_columns
from fused_engine.predict import compute_blocking_hash, get_scored_cache_dir, run_predict_job
from fused_engine.review import (
    compute_oasis_f1_propensities,
    compute_oasis_f1_propensities_duckdb,
    estimate_active_inference_metrics,
    estimate_active_inference_metrics_duckdb,
)
from fused_engine.schemas import MetablockingConfig, ProjectConfigV1
from fused_engine.storage.models import ModelVersion
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path


def _make_job_ctx(store: ProjectStore, params: dict[str, Any]) -> Any:
    return SimpleNamespace(
        job_id="job_mb_oasis_e2e",
        store=store,
        params=params,
        get_duckdb_cursor=store.get_duckdb_cursor,
        is_cancelled=lambda: False,
        check_cancelled=lambda: None,
        report_progress=lambda *_a, **_kw: None,
        record_checkpoint=lambda *_a, **_kw: None,
        is_checkpoint_done=lambda *_a, **_kw: False,
    )


def _seed_project(tmp_path: Path) -> ProjectStore:
    store = ProjectStore.open_project(tmp_path / "mb_oasis_proj", project_name="MB OASIS E2E")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        rows = [
            # 3 true duplicate pairs on tight surname + postcode
            ("1", "Alice", "Zephyr", "Z100", "METRO"),
            ("2", "Alice", "Zephyr", "Z100", "METRO"),
            ("3", "Bob", "Quartz", "Q200", "METRO"),
            ("4", "Bob", "Quartz", "Q200", "METRO"),
            ("5", "Cara", "Nimbus", "N300", "METRO"),
            ("6", "Cara", "Nimbus", "N300", "METRO"),
            # 12 noise records sharing mega-block city='METRO'
            *[(str(i), f"Noise{i}", f"Other{i}", f"P{i}", "METRO") for i in range(7, 19)],
        ]
        con.execute(
            "CREATE TABLE norm_people (unique_id VARCHAR, first_name VARCHAR, surname VARCHAR, postcode VARCHAR, city VARCHAR)"
        )
        con.executemany("INSERT INTO norm_people VALUES (?, ?, ?, ?, ?)", rows)
    comparisons = [
        {
            "output_column_name": "first_name",
            "comparison_levels": [
                {
                    "sql_condition": "first_name_l IS NULL OR first_name_r IS NULL",
                    "label_for_charts": "Null",
                    "is_null_level": True,
                },
                {
                    "sql_condition": "first_name_l = first_name_r",
                    "label_for_charts": "Exact",
                    "m_probability": 0.9,
                    "u_probability": 0.05,
                },
                {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.1, "u_probability": 0.95},
            ],
        },
        {
            "output_column_name": "surname",
            "comparison_levels": [
                {
                    "sql_condition": "surname_l IS NULL OR surname_r IS NULL",
                    "label_for_charts": "Null",
                    "is_null_level": True,
                },
                {
                    "sql_condition": "surname_l = surname_r",
                    "label_for_charts": "Exact",
                    "m_probability": 0.92,
                    "u_probability": 0.02,
                },
                {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.08, "u_probability": 0.98},
            ],
        },
    ]
    cfg = ProjectConfigV1.model_validate(
        {
            "name": "MetaBlocking OASIS E2E",
            "link_mode": "dedupe",
            "sources": [{"name": "people", "unique_id_col": "unique_id"}],
            "blocking": [
                {"id": "b_surname", "rule_sql": "l.surname = r.surname", "enabled": True},
                {"id": "b_city", "rule_sql": "l.city = r.city", "enabled": True},
            ],
            "comparisons": comparisons,
            "metablocking": MetablockingConfig(enabled=False, method="arcs_rcnp", k=2, max_block_size=5).model_dump(),
        }
    )
    store.write_config(cfg.model_dump())
    settings_json: dict[str, Any] = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.05,
        "comparisons": comparisons,
        "blocking_rules_to_generate_predictions": ["l.surname = r.surname", "l.city = r.city"],
    }
    with store.get_sqlite_session() as session:
        session.add(
            ModelVersion(
                version="v1",
                kind="em",
                settings_json=settings_json,
                threshold_weight=0.0,
                applied=True,
                created_at=datetime.now(UTC),
            )
        )
        session.commit()
    return store


@pytest.mark.integration
def test_block_metablock_predict_oasis_e2e(tmp_path: Path) -> None:
    store = _seed_project(tmp_path)
    cfg = store.read_config()

    # 1. Run baseline predict without meta-blocking
    run_predict_job(_make_job_ctx(store, {"model_version": "v1", "mode": "full", "score_floor": -100.0}))
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        raw_hash = compute_blocking_hash(con, {"people": "norm_people"}, cfg["blocking"], link_type="dedupe_only")
        assert extract_metablocking_columns(con, "norm_people", cfg["blocking"]) == ["surname", "city"]
    raw_scored_files = sorted(get_scored_cache_dir(store.project_dir, raw_hash, "v1").glob("*.parquet"))
    raw_count = sum(pq.read_metadata(f).num_rows for f in raw_scored_files)
    assert raw_count > 3

    # 2. Enable meta-blocking (ARCS RCNP, k=2, max_block_size=5 drops the 18-row METRO mega-block)
    cfg["metablocking"] = {"enabled": True, "method": "arcs_rcnp", "k": 2, "max_block_size": 5}
    store.write_config(cfg)
    run_predict_job(_make_job_ctx(store, {"model_version": "v1", "mode": "full", "score_floor": -100.0}))

    with contextlib.closing(store.get_duckdb_cursor()) as con:
        mb_hash = compute_blocking_hash(
            con, {"people": "norm_people"}, cfg["blocking"], link_type="dedupe_only", metablocking=cfg["metablocking"]
        )
        assert mb_hash != raw_hash
        mb_scored_files = sorted(get_scored_cache_dir(store.project_dir, mb_hash, "v1").glob("*.parquet"))
        mb_count = sum(pq.read_metadata(f).num_rows for f in mb_scored_files)
        assert 0 < mb_count < raw_count
        assert mb_count == 3

        # 3. OASIS propensity + active-inference estimation directly over DuckDB scored parquet
        flist = ", ".join(f"'{p.as_posix()}'" for p in mb_scored_files)
        src_sql = f"SELECT 1.0 / (1.0 + pow(2.0, -CAST(match_weight AS DOUBLE))) AS match_probability FROM read_parquet([{flist}])"
        prop_tbl, n_pop = compute_oasis_f1_propensities_duckdb(con, src_sql, threshold_p=0.5, exploration_floor=0.15)
        assert n_pop == mb_count
        db_props = [float(r[0]) for r in con.execute(f"SELECT propensity FROM {prop_tbl} ORDER BY row_idx").fetchall()]
        pop_probs = [float(r[0]) for r in con.execute(src_sql).fetchall()]
        assert db_props == pytest.approx(
            compute_oasis_f1_propensities(pop_probs, threshold_p=0.5, exploration_floor=0.15), rel=1e-9, abs=1e-9
        )

        # Sample all 3 pruned true-match pairs with their OASIS propensities
        sample_rows = [(pop_probs[i], 1.0, db_props[i]) for i in range(n_pop)]
        oasis_db = estimate_active_inference_metrics_duckdb(con, src_sql, sample_rows, threshold_p=0.5)
        oasis_py = estimate_active_inference_metrics(
            pop_probs, list(range(n_pop)), [1] * n_pop, db_props, threshold_p=0.5
        )
        for key in ("tp", "fp", "fn", "total_matches", "precision", "recall", "f1"):
            assert math.isfinite(oasis_db[key])
            assert oasis_db[key] == pytest.approx(oasis_py[key], rel=1e-9, abs=1e-9)
        assert oasis_db["population_size"] == float(mb_count)
        assert oasis_db["sample_size"] == float(n_pop)
        assert oasis_db["f1"] == pytest.approx(1.0)
        con.execute(f"DROP TABLE IF EXISTS {prop_tbl}")

    # Verify duckdb connection stays clean
    with contextlib.closing(duckdb.connect(":memory:")) as check_con:
        assert check_con.execute("SELECT 1").fetchone() == (1,)
