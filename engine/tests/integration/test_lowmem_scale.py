"""Consolidated Boundary, Governor, Low-Memory & Scale Integration Tests."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
import sqlglot
from splink import SettingsCreator, block_on
from sqlglot import exp

from fused_engine.cluster.runner import ClusterSummary, cluster_predictions
from fused_engine.governor import MIN_DUCKDB_MEMORY_BYTES, MemoryGovernor
from fused_engine.normalize import MacroCompiler, register_phonetic_udfs
from fused_engine.predict import block_pairs_chunked, score_pairs_chunked
from fused_engine.schemas import MacroDefinition, MacroStep
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.settings import build_splink_comparison, compile_settings, create_block_on_rule
from fused_engine.splink_layer.training import estimate_u_using_random_sampling
from fused_engine.storage.store import ProjectStore

from .conftest import wait_for_job_async

if TYPE_CHECKING:
    import duckdb
    from httpx import AsyncClient


@pytest.mark.parametrize(
    ("tbl", "ddl", "col"),
    [
        ("t2_empty", "CREATE TABLE t2_empty (unique_id INT, name VARCHAR)", "name"),
        ("t2_nulls", "CREATE TABLE t2_nulls (unique_id INT, name VARCHAR, dob VARCHAR); INSERT INTO t2_nulls VALUES (1,NULL,NULL),(2,NULL,NULL)", "name"),
        ("t2_single", "CREATE TABLE t2_single (unique_id INT, name VARCHAR); INSERT INTO t2_single VALUES (1,'Alice')", "name"),
        ("t2_keywords", 'CREATE TABLE t2_keywords (unique_id INT, "first name" VARCHAR, "order" VARCHAR)', "order"),
    ],
)
def test_linker_table_and_settings_boundaries(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, tbl: str, ddl: str, col: str) -> None:
    ephemeral_duckdb_con.execute(ddl)
    settings = SettingsCreator(link_type="dedupe_only", comparisons=[cl.ExactMatch(col)])
    assert create_splink_linker(ephemeral_duckdb_con, {tbl: tbl}, settings, tmp_path) is not None
    assert compile_settings({"link_type": "dedupe_only", "comparisons": [cl.ExactMatch(col)], "probability_two_random_records_match": 1e-6}) is not None


def test_blocking_comparison_governor_and_adversarial_boundaries(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    with pytest.raises(IndexError, match="tuple index out of range"):
        create_block_on_rule()
    assert create_block_on_rule("surname", arrays_to_explode=[]) is not None
    assert not bool(sqlglot.parse_one("l.surname = r.surname AND l.dob = r.dob", read="duckdb").find(exp.AggFunc))
    assert build_splink_comparison("LevenshteinAtThresholds", "name", distance_thresholds=[0]) is not None
    assert build_splink_comparison("JaroWinklerAtThresholds", "name", score_thresholds=[1.0, 0.0]) is not None
    assert build_splink_comparison("ArrayIntersectAtSizes", "tags", size_thresholds=[1]) is not None

    store = ProjectStore(tmp_path / "clean_proj")
    store.initialize_layout("Clean Proj")
    assert store.temp_dir.exists()
    store.close()
    assert not Path("project.duckdb").exists()
    assert list(Path().glob("*.duckdb")) == []

    assert MemoryGovernor().calculate_duckdb_memory_limit() >= MIN_DUCKDB_MEMORY_BYTES
    assert ephemeral_duckdb_con.execute("SELECT strlen(?)", ["John\x00Smith"]).fetchone() == (10,)
    emoji = "🧑‍💻 Special Entity 🌍"
    assert ephemeral_duckdb_con.execute("SELECT ?", [emoji]).fetchone() == (emoji,)

    cur1 = ephemeral_duckdb_con.cursor()
    cur2 = ephemeral_duckdb_con.cursor()
    try:
        assert cur1.execute("SELECT 42").fetchone() == (42,)
        assert cur2.execute("SELECT 99").fetchone() == (99,)
    finally:
        cur1.close()
        cur2.close()


@pytest.mark.asyncio
async def test_api_boundary_payloads(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    assert (await client.put("/api/v1/blocking/rules", json=[])).json() == []
    assert (await client.post("/api/v1/blocking/analyse", json={"rules": []})).json()["results"] == []

    r1 = await client.get("/api/v1/comparisons/palette")
    r2 = await client.get("/api/v1/comparisons/palette")
    assert r1.status_code == 200
    assert r1.json() == r2.json()

    rules50 = [{"id": f"r_{i}", "rule_sql": f"l.col_{i} = r.col_{i}", "description": ""} for i in range(50)]
    assert len((await client.put("/api/v1/blocking/rules", json=rules50)).json()) == 50

    r_train = await client.post("/api/v1/training/run", json={"kind": "unknown_algo"})
    assert r_train.status_code == 422
    assert r_train.headers["content-type"].startswith("application/problem+json")
    p_train = r_train.json()
    assert p_train["code"] == "FUSE_VALIDATION_ERROR"
    assert p_train["remediation"]

    r_preflight = await client.post("/api/v1/predict/preflight", json={})
    assert r_preflight.status_code == 409
    assert r_preflight.headers["content-type"].startswith("application/problem+json")
    p_preflight = r_preflight.json()
    assert p_preflight["code"] == "NO_INPUT_TABLES"
    assert p_preflight["remediation"]

    r_predict = await client.post("/api/v1/predict", json={})
    assert r_predict.status_code == 422
    assert r_predict.headers["content-type"].startswith("application/problem+json")
    p_predict = r_predict.json()
    assert p_predict["code"] == "FUSE_VALIDATION_ERROR"
    assert p_predict["remediation"]

    assert (await client.get("/api/v1/dashboard/cluster-metrics")).json()["total_clusters"] >= 0
    r_cl = await client.post("/api/v1/predict/cluster", json={"model_version": "v1"})
    assert r_cl.status_code == 202
    await wait_for_job_async(temp_project_store, r_cl.json()["job_id"])


def _seed_synth_spill_table(con: duckdb.DuckDBPyConnection, row_count: int) -> None:
    dob_span = 160 if row_count >= 100_000 else 30
    fn_cycle = 64_000 if row_count >= 100_000 else 12_000
    con.execute(
        "CREATE TABLE src_synth_lowmem AS "
        "WITH roots AS ("
        "SELECT "
        "['Baker','Carter','Davis','Evans','Foster','Green','Harris','Jones','King','Lewis','Mason','Nelson','Owens','Parker','Quinn','Roberts','Smith','Taylor','Walker','Young'] AS pfx, "
        "['son','ton','field','ford','wood','brook','man','berg','stein','well','more','land','ridge','dale','vale','crest','shaw','wick','worth','by'] AS sfx"
        ") "
        "SELECT "
        "i AS unique_id, "
        f"'First_' || (((i % 25) * 2) + ((i // {fn_cycle}) // 2)) AS first_name, "
        "roots.pfx[(i % 20) + 1] || roots.sfx[((i // 20) % 20) + 1] AS surname, "
        f"strftime(DATE '1960-01-01' + CAST((i // 400) % {dob_span} AS INTEGER), '%Y-%m-%d') AS dob "
        f"FROM range(1, {row_count + 1}) t(i), roots"
    )
    macro = MacroDefinition(id="m_surname_dm", name="Surname Double Metaphone", input_column="surname", output_column="surname_dm", steps=[MacroStep(type="double_metaphone", params={"return_mode": "primary"})])
    norm_sql = MacroCompiler.compile_table_materialization_sql(
        source_name="synth_lowmem", macros=[macro], raw_columns=["unique_id", "first_name", "surname", "dob"], distinct_ratios={"surname": 400 / row_count}, target_table="norm_synth_lowmem"
    )
    assert "SELECT DISTINCT" in norm_sql
    assert "__dict_" in norm_sql
    con.execute(norm_sql)
    assert con.execute("SELECT COUNT(*), COUNT(surname_dm) FROM norm_synth_lowmem").fetchone() == (row_count, row_count)
    con.execute("DROP TABLE src_synth_lowmem")


def _run_bounded_spill_pipeline(proj_dir: Path, *, row_count: int, memory_limit: str, max_u_pairs: int) -> tuple[ClusterSummary, float, int]:
    t0 = time.perf_counter()
    with ProjectStore.open_project(proj_dir) as store:
        con = store.get_duckdb_connection()
        con.execute(f"SET memory_limit='{memory_limit}'; SET threads=2; SET preserve_insertion_order=false; SET temp_directory='{store.temp_dir.as_posix()}'")
        configured_temp = con.execute("SELECT current_setting('temp_directory')").fetchone()
        assert configured_temp is not None
        assert Path(str(configured_temp[0])).resolve() == store.temp_dir.resolve()
        assert store.temp_dir.is_dir()

        register_phonetic_udfs(con)
        _seed_synth_spill_table(con, row_count)

        rule_sql = "l.surname_dm = r.surname_dm AND l.dob = r.dob"
        settings = SettingsCreator(link_type="dedupe_only", blocking_rules_to_generate_predictions=[block_on("surname_dm", "dob")], comparisons=[cl.ExactMatch("first_name"), cl.ExactMatch("surname"), cl.ExactMatch("dob")])
        linker = create_splink_linker(con=con, input_tables={"norm_synth_lowmem": "norm_synth_lowmem"}, settings=settings, temp_dir=store.temp_dir / "splink_work")
        estimate_u_using_random_sampling(linker, max_pairs=max_u_pairs, seed=42)

        blocked_dir = store.pairs_dir / "spill_run" / "blocked"
        scored_dir = store.pairs_dir / "spill_run" / "scored" / "v1"
        bfiles = block_pairs_chunked(con=con, table_name="norm_synth_lowmem", output_dir=blocked_dir, num_chunks=2, linker=linker, rules=[rule_sql])
        assert len(bfiles) >= 1
        total_blocked = sum(pq.read_metadata(p).num_rows for p in bfiles)

        sfiles = score_pairs_chunked(con=con, blocked_dir=blocked_dir, output_dir=scored_dir, linker=linker, threshold_match_weight=-5.0, blocked_files=bfiles)
        assert len(sfiles) >= 1
        assert "first_name_l" not in set(pq.read_schema(sfiles[0]).names)
        assert list(blocked_dir.glob("*.tmp*")) == []
        assert list(scored_dir.glob("*.tmp*")) == []

        summary = cluster_predictions(con=con, scored_dir=scored_dir, threshold_match_weight=2.0, output_table="clusters_lowmem", input_tables=["norm_synth_lowmem"])
        elapsed_s = time.perf_counter() - t0
        leaked_splink = con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '\\_\\_splink\\_\\_%' ESCAPE '\\' AND table_name NOT LIKE '\\_\\_splink\\_\\_input\\_table\\_%' ESCAPE '\\'").fetchall()
        assert leaked_splink == []

    with ProjectStore.open_project(proj_dir) as reopened:
        assert reopened.temp_dir.is_dir()
        assert list(reopened.temp_dir.iterdir()) == []

    return summary, elapsed_s, total_blocked


def test_bounded_128mb_25k_row_spill_smoke(tmp_path: Path) -> None:
    """Commit-gated (<5s) 25k-row 128MB DuckDB spill smoke test verifying <project>/temp configuration and cleanup."""
    summary, elapsed_s, total_blocked = _run_bounded_spill_pipeline(tmp_path / "spill_25k_proj", row_count=25_000, memory_limit="128MB", max_u_pairs=15_000)
    assert total_blocked > 0
    assert summary.total_records == 25_000
    assert summary.multi_record_clusters > 0
    assert elapsed_s < 5.0, f"25k-row 128MB spill smoke took {elapsed_s:.2f}s (>= 5s)"


@pytest.mark.lowmem
def test_lowmem_300mb_spill_chunked_blocking_and_scoring(tmp_path: Path) -> None:
    """Full 250k-row 300MB DuckDB spill stress test verifying <project>/temp configuration and clean post-job state."""
    summary, elapsed_s, total_blocked = _run_bounded_spill_pipeline(tmp_path / "lowmem_300mb_proj", row_count=250_000, memory_limit="300MB", max_u_pairs=50_000)
    assert 200_000 <= total_blocked <= 600_000
    assert summary.total_records == 250_000
    assert summary.multi_record_clusters > 0
    assert elapsed_s < 15.0, f"250k-row 300MB spill pipeline took {elapsed_s:.2f}s (>= 15s)"
