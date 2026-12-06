"""10M-row constrained-RAM scale benchmark harness for the FUSE entity-resolution pipeline."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import shutil
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import psutil
import splink.comparison_library as cl

from fused_engine import sqlutil as su
from fused_engine.cluster.runner import run_cluster_job
from fused_engine.comparisons import hoist_sentinel_null_level
from fused_engine.governor import MemoryGovernor
from fused_engine.ingest import IngestPipeline
from fused_engine.jobs.context import JobContext
from fused_engine.normalize import run_normalize_job
from fused_engine.predict import run_predict_job
from fused_engine.profile import run_profile_job
from fused_engine.storage.models import Job
from fused_engine.storage.store import ProjectStore
from fused_engine.training import run_training_job

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_RSS_OVERHEAD_MULTIPLIER = 1.35
_MIB = 1024 * 1024


@dataclass(frozen=True)
class StageMetric:
    """Timing and peak resource telemetry for a single benchmark stage."""

    stage: str
    duration_s: float
    peak_rss_mb: float
    peak_temp_spill_bytes: int


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete benchmark run summary."""

    rows: int
    duplicate_rate: float
    seed: int
    ram_limit_mb: int
    effective_rss_budget_mb: float
    rss_overhead_note: str
    peak_rss_mb: float
    peak_temp_spill_bytes: int
    scored_pair_count: int
    cluster_count: int | None
    rows_per_sec: float
    pairs_per_sec: float
    total_duration_s: float
    pipeline_duration_s: float
    skip_cluster: bool
    passed: bool
    stages: list[StageMetric]


class _ResourceMonitor:
    """Lightweight daemon sampler tracking peak process RSS and temp spill bytes."""

    def __init__(self, temp_dir: Path, interval_s: float = 0.5) -> None:
        self._temp_dir = temp_dir
        self._interval_s = interval_s
        self._proc = psutil.Process()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._peak_rss = 0
        self._peak_spill = 0
        self._stage_peak_rss = 0
        self._stage_peak_spill = 0
        self._thread: threading.Thread | None = None

    def _dir_bytes(self) -> int:
        if not self._temp_dir.is_dir():
            return 0
        total = 0
        with contextlib.suppress(OSError):
            for p in self._temp_dir.rglob("*"):
                if p.is_file():
                    with contextlib.suppress(OSError):
                        total += p.stat().st_size
        return total

    def sample(self) -> None:
        """Take one synchronous RSS and temp-spill sample."""
        rss = int(self._proc.memory_info().rss)
        spill = self._dir_bytes()
        with self._lock:
            self._peak_rss = max(self._peak_rss, rss)
            self._peak_spill = max(self._peak_spill, spill)
            self._stage_peak_rss = max(self._stage_peak_rss, rss)
            self._stage_peak_spill = max(self._stage_peak_spill, spill)

    def reset_stage_peaks(self) -> None:
        """Reset per-stage watermarks while preserving run-wide peaks."""
        with self._lock:
            self._stage_peak_rss = 0
            self._stage_peak_spill = 0
        self.sample()

    def stage_peaks(self) -> tuple[float, int]:
        """Return (peak_rss_mb, peak_temp_spill_bytes) for the current stage."""
        self.sample()
        with self._lock:
            return round(self._stage_peak_rss / _MIB, 2), int(self._stage_peak_spill)

    def run_peaks(self) -> tuple[float, int]:
        """Return (peak_rss_mb, peak_temp_spill_bytes) across the full run."""
        self.sample()
        with self._lock:
            return round(self._peak_rss / _MIB, 2), int(self._peak_spill)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            self.sample()

    def __enter__(self) -> _ResourceMonitor:
        self.sample()
        self._thread = threading.Thread(target=self._loop, name="fuse-bench-rss", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.sample()


def _build_synth_query(rows: int, seed: int, duplicate_rate: float) -> str:
    n_entities = max(1, round(rows * (1.0 - duplicate_rate)))
    s0, s1, s2, s3 = seed, seed + 1, seed + 2, seed + 3
    return f"""
        WITH base AS (
            SELECT
                i AS unique_id,
                CASE WHEN i <= {n_entities} THEN i ELSE ((i - {n_entities} - 1) % {n_entities}) + 1 END AS cluster,
                i > {n_entities} AS is_dup,
                CAST((hash(i, CAST({s0} AS BIGINT)) % 5) AS INTEGER) AS variant
            FROM range(1, {rows + 1}) t(i)
        ),
        entities AS (
            SELECT
                unique_id,
                cluster,
                is_dup,
                variant,
                'first' || LPAD(CAST((hash(cluster, CAST({s0} AS BIGINT)) % 2000) AS VARCHAR), 4, '0') AS fn_base,
                'last' || LPAD(CAST((hash(cluster, CAST({s1} AS BIGINT)) % 2500) AS VARCHAR), 4, '0') AS sn_base,
                1945 + CAST((hash(cluster, CAST({s2} AS BIGINT)) % 60) AS INTEGER) AS yr_base,
                1 + CAST(((hash(cluster, CAST({s2} AS BIGINT)) // 60) % 12) AS INTEGER) AS mo_base,
                1 + CAST(((hash(cluster, CAST({s2} AS BIGINT)) // 720) % 28) AS INTEGER) AS dy_base,
                LPAD(CAST(10000 + (hash(cluster, CAST({s3} AS BIGINT)) % 90000) AS VARCHAR), 5, '0') AS zip_code
            FROM base
        ),
        perturbed AS (
            SELECT
                unique_id,
                CASE
                    WHEN is_dup AND variant = 0 THEN '  ' || upper(fn_base) || ' '
                    WHEN is_dup AND variant = 1 THEN substr(fn_base, 1, 3) || 'x' || substr(fn_base, 5)
                    ELSE fn_base
                END AS first_name,
                CASE
                    WHEN is_dup AND variant = 0 THEN ' ' || upper(sn_base) || '  '
                    WHEN is_dup AND variant = 2 THEN substr(sn_base, 1, 3) || 'z' || substr(sn_base, 5)
                    ELSE sn_base
                END AS surname,
                CASE WHEN is_dup AND variant = 3 THEN yr_base + 1 ELSE yr_base END AS dob_year,
                mo_base,
                dy_base,
                zip_code,
                CASE
                    WHEN is_dup AND variant = 4 THEN fn_base || '_' || sn_base || '@example.org'
                    WHEN is_dup AND variant = 0 THEN upper(fn_base || '.' || sn_base || '@example.com')
                    ELSE fn_base || '.' || sn_base || '@example.com'
                END AS email,
                cluster
            FROM entities
        )
        SELECT
            unique_id,
            first_name,
            surname,
            CAST(dob_year AS VARCHAR) || '-' || LPAD(CAST(mo_base AS VARCHAR), 2, '0') || '-' || LPAD(CAST(dy_base AS VARCHAR), 2, '0') AS dob,
            dob_year,
            zip_code,
            email,
            cluster
        FROM perturbed
    """  # noqa: S608


def synthesize_benchmark_parquet(
    output_path: Path, rows: int, *, seed: int = 42, duplicate_rate: float = 0.30, memory_limit_mb: int = 4096
) -> Path:
    """Synthesize a deterministic entity-resolution Parquet dataset purely in DuckDB SQL."""
    if rows < 1:
        raise ValueError(f"rows must be >= 1, got {rows}")
    if not (0.0 <= duplicate_rate < 1.0):
        raise ValueError(f"duplicate_rate must be in [0.0, 1.0), got {duplicate_rate}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mem_str = f"{max(256, memory_limit_mb)}MiB"
    con = duckdb.connect(":memory:")
    try:
        con.execute("PRAGMA autoinstall_known_extensions=false; PRAGMA autoload_known_extensions=false;")
        con.execute(f"SET memory_limit = {su.sql_str(mem_str)}; SET preserve_insertion_order = false;")
        query = _build_synth_query(rows, seed, duplicate_rate)
        con.execute(
            f"COPY ({query}) TO {su.sql_str(output_path.resolve())} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880);"
        )
    finally:
        con.close()
    return output_path


def _clean_text_macro(col: str) -> dict[str, Any]:
    steps = [
        {"type": "trim", "params": {}},
        {"type": "lowercase", "params": {}},
        {"type": "null_if", "params": {"values": [""]}},
    ]
    return {"id": f"macro_{col}", "name": f"Clean {col}", "input_column": col, "output_column": col, "steps": steps}


def _benchmark_comparisons() -> list[dict[str, Any]]:
    jw_cols = ("first_name", "surname", "email")
    exact_cols = ("dob", "zip_code")
    jw_cmps = [
        hoist_sentinel_null_level(
            cl.JaroWinklerAtThresholds(c, [0.92, 0.80]).create_comparison_dict("duckdb")
        ).model_dump()
        for c in jw_cols
    ]
    exact_cmps = [
        hoist_sentinel_null_level(cl.ExactMatch(c).create_comparison_dict("duckdb")).model_dump() for c in exact_cols
    ]
    return [*jw_cmps, *exact_cmps]


def _configure_project(store: ProjectStore, ram_limit_mb: int) -> None:
    blocking = [
        {
            "id": "br_zip_dob_year",
            "rule_sql": 'l."zip_code" = r."zip_code" AND l."dob_year" = r."dob_year"',
            "description": "Zip code and birth year",
        },
        {
            "id": "br_surname_zip",
            "rule_sql": 'l."surname" = r."surname" AND l."zip_code" = r."zip_code"',
            "description": "Surname and zip code",
        },
    ]
    cfg = {
        **store.read_config(),
        "link_mode": "dedupe",
        "governor_memory_limit_mb": ram_limit_mb,
        "macros": [_clean_text_macro(c) for c in ("first_name", "surname", "email")],
        "blocking": blocking,
        "training_rules": [b["rule_sql"] for b in blocking],
        "comparisons": _benchmark_comparisons(),
        "truth_col": "cluster",
    }
    store.write_config(cfg)


def _make_job_context(store: ProjectStore, job_id: str, kind: str, params: dict[str, Any]) -> JobContext:
    with store.get_sqlite_session() as sess:
        if sess.get(Job, job_id) is None:
            sess.add(Job(id=job_id, kind=kind, params_json=params, status="running"))
    return JobContext(job_id=job_id, kind=kind, params=params, store=store, cancel_flag=threading.Event())


def _timed_stage(monitor: _ResourceMonitor, stages: list[StageMetric], name: str, fn: Callable[[], object]) -> float:
    monitor.reset_stage_peaks()
    t0 = time.perf_counter()
    fn()
    dt = round(time.perf_counter() - t0, 4)
    rss_mb, spill_bytes = monitor.stage_peaks()
    stages.append(StageMetric(stage=name, duration_s=dt, peak_rss_mb=rss_mb, peak_temp_spill_bytes=spill_bytes))
    return dt


def _collect_counts(store: ProjectStore, *, skip_cluster: bool) -> tuple[int, int | None]:
    scored_pairs = int(store.get_table_count("scored_pairs") or 0)
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        if scored_pairs == 0 and su.table_exists(cur, "scored_pairs"):
            row = cur.execute("SELECT COUNT(*) FROM scored_pairs").fetchone()
            scored_pairs = int(row[0]) if row else 0
        if skip_cluster or not su.table_exists(cur, "clusters"):
            return scored_pairs, None
        crow = cur.execute("SELECT COUNT(DISTINCT cluster_id) FROM clusters").fetchone()
        return scored_pairs, (int(crow[0]) if crow else 0)


def _execute_pipeline(
    project_dir: Path,
    input_pq: Path,
    *,
    rows: int,
    ram_limit_mb: int,
    seed: int,
    duplicate_rate: float,
    skip_cluster: bool,
) -> BenchmarkReport:
    stages: list[StageMetric] = []
    gov = MemoryGovernor(override_mem_limit=ram_limit_mb * _MIB)
    with _ResourceMonitor(project_dir / "temp") as monitor:
        _timed_stage(
            monitor,
            stages,
            "generate",
            lambda: synthesize_benchmark_parquet(
                input_pq, rows, seed=seed, duplicate_rate=duplicate_rate, memory_limit_mb=ram_limit_mb
            ),
        )
        with ProjectStore(project_dir, governor=gov) as store:
            store.initialize_layout("bench_10m_scale")
            t_pipe = time.perf_counter()
            _timed_stage(
                monitor,
                stages,
                "ingest",
                lambda: IngestPipeline(store).ingest_source(
                    "bench", input_pq, unique_id_col="unique_id", truth_col="cluster"
                ),
            )
            _configure_project(store, ram_limit_mb)
            _timed_stage(
                monitor,
                stages,
                "profile",
                lambda: run_profile_job(_make_job_context(store, "bench_profile", "profile", {"source_name": "bench"})),
            )
            _timed_stage(
                monitor,
                stages,
                "normalize",
                lambda: run_normalize_job(
                    _make_job_context(store, "bench_normalize", "normalize", {"source_name": "bench"})
                ),
            )
            _timed_stage(
                monitor,
                stages,
                "train",
                lambda: run_training_job(
                    _make_job_context(store, "bench_train", "train", {"kind": "em", "seed": seed, "applied": True})
                ),
            )
            predict_s = _timed_stage(
                monitor,
                stages,
                "predict",
                lambda: run_predict_job(
                    _make_job_context(store, "bench_predict", "predict", {"mode": "full", "seed": seed})
                ),
            )
            if not skip_cluster:
                mv = store.get_active_or_latest_model()
                thr = float(mv.threshold_weight) if mv is not None else 2.0
                _timed_stage(
                    monitor,
                    stages,
                    "cluster",
                    lambda: run_cluster_job(
                        _make_job_context(
                            store,
                            "bench_cluster",
                            "cluster",
                            {"auto_threshold": False, "threshold": thr, "truth_col": "cluster"},
                        )
                    ),
                )
            pipeline_s = round(time.perf_counter() - t_pipe, 4)
            scored_pairs, clusters = _collect_counts(store, skip_cluster=skip_cluster)
        peak_rss_mb, peak_spill = monitor.run_peaks()
    total_s = round(sum(s.duration_s for s in stages), 4)
    budget_mb = round(ram_limit_mb * _RSS_OVERHEAD_MULTIPLIER, 2)
    return BenchmarkReport(
        rows=rows,
        duplicate_rate=duplicate_rate,
        seed=seed,
        ram_limit_mb=ram_limit_mb,
        effective_rss_budget_mb=budget_mb,
        rss_overhead_note="1.35x process overhead allowance for Python/Splink/DuckDB runtime",
        peak_rss_mb=peak_rss_mb,
        peak_temp_spill_bytes=peak_spill,
        scored_pair_count=scored_pairs,
        cluster_count=clusters,
        rows_per_sec=round(rows / max(pipeline_s, 1e-6), 2),
        pairs_per_sec=round(scored_pairs / max(predict_s, 1e-6), 2),
        total_duration_s=total_s,
        pipeline_duration_s=pipeline_s,
        skip_cluster=skip_cluster,
        passed=math.isfinite(peak_rss_mb) and peak_rss_mb <= budget_mb,
        stages=stages,
    )


def run_benchmark(
    *,
    rows: int = 10_000_000,
    ram_limit_mb: int = 4096,
    work_dir: Path | None = None,
    keep_work_dir: bool = False,
    seed: int = 42,
    duplicate_rate: float = 0.30,
    skip_cluster: bool = False,
) -> BenchmarkReport:
    """Execute the end-to-end FUSE scale benchmark and return structured metrics."""
    auto_tmp = work_dir is None
    root = Path(tempfile.mkdtemp(prefix="fuse_bench_10m_")) if work_dir is None else work_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        return _execute_pipeline(
            root / "project",
            root / "synth_input.parquet",
            rows=rows,
            ram_limit_mb=ram_limit_mb,
            seed=seed,
            duplicate_rate=duplicate_rate,
            skip_cluster=skip_cluster,
        )
    finally:
        if auto_tmp and not keep_work_dir:
            shutil.rmtree(root, ignore_errors=True)


def _format_table(report: BenchmarkReport) -> str:
    lines = [
        f"FUSE Scale Benchmark ({report.rows:,} rows | RAM limit={report.ram_limit_mb} MiB | 1.35x budget={report.effective_rss_budget_mb:.1f} MiB)",
        f"{'Stage':<12} {'Time (s)':>10} {'Peak RSS (MiB)':>16} {'Temp Spill (MiB)':>18}",
        "-" * 60,
    ]
    for st in report.stages:
        lines.append(
            f"{st.stage:<12} {st.duration_s:>10.3f} {st.peak_rss_mb:>16.2f} {st.peak_temp_spill_bytes / _MIB:>18.2f}"
        )
    lines.extend(
        [
            "-" * 60,
            f"Pipeline: {report.pipeline_duration_s:.3f}s ({report.rows_per_sec:,.1f} rows/s) | Pairs: {report.scored_pair_count:,} ({report.pairs_per_sec:,.1f} pairs/s)",
            f"Clusters: {report.cluster_count if report.cluster_count is not None else 'skipped'} | Peak RSS: {report.peak_rss_mb:.2f} MiB | Status: {'PASS' if report.passed else 'FAIL'}",
        ]
    )
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="10M-row constrained-RAM scale benchmark for FUSE.")
    parser.add_argument("--rows", type=int, default=10_000_000, help="Number of synthetic rows (default: 10000000)")
    parser.add_argument(
        "--ram-limit-mb", type=int, default=4096, help="DuckDB/governor memory limit in MiB (default: 4096)"
    )
    parser.add_argument("--work-dir", type=Path, default=None, help="Working directory (defaults to temp dir)")
    parser.add_argument("--keep-work-dir", action="store_true", help="Keep auto-created temp work directory")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON benchmark report")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument(
        "--duplicate-rate", type=float, default=0.30, help="Fraction of duplicate records in [0, 1) (default: 0.30)"
    )
    parser.add_argument("--skip-cluster", action="store_true", help="Skip the clustering stage")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the FUSE constrained-RAM scale benchmark."""
    args = _parse_args(argv)
    report = run_benchmark(
        rows=args.rows,
        ram_limit_mb=args.ram_limit_mb,
        work_dir=args.work_dir,
        keep_work_dir=args.keep_work_dir,
        seed=args.seed,
        duplicate_rate=args.duplicate_rate,
        skip_cluster=args.skip_cluster,
    )
    print(_format_table(report))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
