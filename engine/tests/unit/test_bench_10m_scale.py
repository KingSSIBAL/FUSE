"""Unit & smoke tests for tools/bench_10m_scale.py constrained-RAM scale benchmark harness."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_bench_module() -> Any:
    script_path = _REPO_ROOT / "tools" / "bench_10m_scale.py"
    spec = importlib.util.spec_from_file_location("bench_10m_scale", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_synthesize_benchmark_parquet_deterministic_temp_dir_and_validated(tmp_path: Path) -> None:
    """Verify DuckDB-only synthesis uses temp_directory, produces skewed collisions & Unicode/synonym variants deterministically."""
    bench = _load_bench_module()
    pq_a = tmp_path / "synth_a.parquet"
    pq_b = tmp_path / "synth_b.parquet"
    synth_tmp = tmp_path / "synth_spill"

    bench.synthesize_benchmark_parquet(
        pq_a, rows=200, seed=7, duplicate_rate=0.25, memory_limit_mb=256, temp_dir=synth_tmp
    )
    bench.synthesize_benchmark_parquet(pq_b, rows=200, seed=7, duplicate_rate=0.25, memory_limit_mb=256)

    assert synth_tmp.is_dir()
    assert pq.read_metadata(pq_a).num_rows == 200
    assert set(pq.read_schema(pq_a).names) == {
        "unique_id",
        "first_name",
        "surname",
        "dob",
        "dob_year",
        "zip_code",
        "email",
        "cluster",
    }
    con = duckdb.connect(":memory:")
    try:
        rows_a = con.execute("SELECT * FROM read_parquet(?) ORDER BY unique_id", [str(pq_a)]).fetchall()
        rows_b = con.execute("SELECT * FROM read_parquet(?) ORDER BY unique_id", [str(pq_b)]).fetchall()
        distinct_clusters = con.execute("SELECT COUNT(DISTINCT cluster) FROM read_parquet(?)", [str(pq_a)]).fetchone()
    finally:
        con.close()
    assert rows_a == rows_b
    assert distinct_clusters == (150,)
    with pytest.raises(ValueError, match="rows must be >= 1"):
        bench.synthesize_benchmark_parquet(tmp_path / "bad.parquet", rows=0)
    with pytest.raises(ValueError, match="duplicate_rate"):
        bench.synthesize_benchmark_parquet(tmp_path / "bad2.parquet", rows=10, duplicate_rate=1.0)


def test_bench_10m_scale_cli_realistic_pipeline_and_json_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify end-to-end 9-stage realistic benchmark (Stacks A/D/E/F + NFKC/phonetics/synonyms) and JSON report."""
    bench = _load_bench_module()
    work_dir = tmp_path / "bench_work"
    report_path = tmp_path / "out" / "report.json"

    rc = bench.main(
        [
            "--rows",
            "300",
            "--ram-limit-mb",
            "512",
            "--work-dir",
            str(work_dir),
            "--output-json",
            str(report_path),
            "--seed",
            "42",
        ]
    )
    stdout = capsys.readouterr().out

    assert rc == 0
    assert "FUSE Scale Benchmark (300 rows | RAM limit=512 MiB" in stdout
    assert report_path.is_file()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["rows"] == 300
    assert payload["ram_limit_mb"] == 512
    assert payload["effective_rss_budget_mb"] == pytest.approx(512 * 1.35)
    assert payload["passed"] is True
    assert payload["peak_rss_mb"] > 0.0
    assert payload["peak_temp_spill_bytes"] >= 0
    assert payload["scored_pair_count"] > 0
    assert payload["false_positive_block_pairs"] > 0
    assert 1 <= payload["cluster_count"] < 300
    assert payload["hairball_topology_clusters"] > 0
    assert payload["incremental_matched_count"] > 0
    assert payload["golden_export_rows"] > 0
    assert payload["rows_per_sec"] > 0.0
    assert payload["pairs_per_sec"] > 0.0
    stage_names = [s["stage"] for s in payload["stages"]]
    assert stage_names == [
        "generate",
        "ingest",
        "profile",
        "normalize",
        "train",
        "predict",
        "cluster",
        "incremental",
        "export",
    ]
    assert all(s["duration_s"] >= 0.0 and s["peak_rss_mb"] > 0.0 for s in payload["stages"])


def test_f077_zero_work_fails_and_multi_run_suite_aggregates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify F-077: zero scored pairs or zero clusters fail `passed`, and --runs/--warmup report p50/p95 stats (Q5)."""
    bench = _load_bench_module()

    # Zero scored pairs must fail passed (Q4/Q7)
    monkeypatch.setattr(bench, "_collect_counts", lambda _store, *, skip_cluster: (0, 0, None if skip_cluster else 5))
    rep_zero_pairs = bench.run_benchmark(rows=60, ram_limit_mb=512, seed=42, skip_cluster=True)
    assert rep_zero_pairs.scored_pair_count == 0
    assert rep_zero_pairs.passed is False

    # Zero clusters with skip_cluster=False must fail passed
    monkeypatch.setattr(bench, "_collect_counts", lambda _store, *, skip_cluster: (10, 2, 0))
    rep_zero_clusters = bench.run_benchmark(rows=60, ram_limit_mb=512, seed=42, skip_cluster=False)
    assert rep_zero_clusters.passed is False

    # Broken no-op incremental stage (empty assigned/bridges_queued) must fail passed (w5-verifier #3)
    monkeypatch.undo()
    monkeypatch.setattr(
        bench,
        "match_incremental_subgraph",
        lambda **_kw: {"assigned": [], "touched_clusters": [], "bridges_queued": []},
    )
    rep_zero_inc = bench.run_benchmark(rows=60, ram_limit_mb=512, seed=42, skip_cluster=False)
    assert rep_zero_inc.incremental_matched_count == 0
    assert rep_zero_inc.passed is False

    # Restore real _collect_counts and verify multi-run suite (--runs 2 --warmup 1)
    monkeypatch.undo()
    suite_json = tmp_path / "suite.json"
    rc = bench.main(
        [
            "--rows",
            "60",
            "--ram-limit-mb",
            "512",
            "--seed",
            "42",
            "--skip-cluster",
            "--runs",
            "2",
            "--warmup",
            "1",
            "--output-json",
            str(suite_json),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "Suite (2 runs, 1 warmup):" in out
    data = json.loads(suite_json.read_text(encoding="utf-8"))
    assert data["summary"]["runs"] == 2
    assert data["summary"]["warmup_runs"] == 1
    assert data["summary"]["all_passed"] is True
    assert data["summary"]["min_pipeline_duration_s"] <= data["summary"]["median_pipeline_duration_s"]
    assert data["summary"]["median_pipeline_duration_s"] <= data["summary"]["p95_pipeline_duration_s"]
    assert len(data["all_runs"]) == 2

    with pytest.raises(ValueError, match="runs must be >= 1"):
        bench.run_benchmark_suite(runs=0, rows=60)
    with pytest.raises(ValueError, match="warmup must be >= 0"):
        bench.run_benchmark_suite(runs=1, warmup=-1, rows=60)


def test_run_benchmark_skip_cluster_and_auto_temp_cleanup() -> None:
    """Verify skip_cluster=True omits clustering/incremental/export and cleans up auto-created temp work dir."""
    bench = _load_bench_module()

    report = bench.run_benchmark(rows=60, ram_limit_mb=512, seed=42, skip_cluster=True)

    assert report.passed is True
    assert report.skip_cluster is True
    assert report.cluster_count is None
    assert [s.stage for s in report.stages] == ["generate", "ingest", "profile", "normalize", "train", "predict"]
