"""Constrained-RAM realistic multi-stage scale benchmark harness for the FUSE entity-resolution pipeline."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import shutil
import statistics
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import psutil
import pyarrow.parquet as pq
import splink.comparison_library as cl
from sqlalchemy import func, select

from fused_engine import sqlutil as su
from fused_engine.cluster.correlation import compute_cluster_topology_diagnostics
from fused_engine.cluster.incremental import match_incremental_subgraph
from fused_engine.cluster.runner import run_cluster_job
from fused_engine.comparisons import hoist_sentinel_null_level
from fused_engine.export import run_export_job
from fused_engine.governor import MemoryGovernor
from fused_engine.ingest import IngestPipeline
from fused_engine.jobs.context import JobContext
from fused_engine.libraries import SynonymStore
from fused_engine.normalize import run_normalize_job
from fused_engine.predict import run_predict_job
from fused_engine.profile import run_profile_job
from fused_engine.storage.models import ClusterTombstone, Job
from fused_engine.storage.store import ProjectStore
from fused_engine.training import run_training_job

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_RSS_OVERHEAD_MULTIPLIER = 1.35
_MIB = 1024 * 1024
_FULLWIDTH_O = "\uff2f"
_FULLWIDTH_S = "\uff33"
_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("bob", "robert"),
    ("bill", "william"),
    ("jon", "john"),
    ("kathy", "katherine"),
    ("steve", "stephen"),
    ("smyth", "smith"),
    ("mueller", "miller"),
    ("jonson", "johnson"),
)


@dataclass(frozen=True)
class StageMetric:
    stage: str
    duration_s: float
    peak_rss_mb: float
    peak_temp_spill_bytes: int


@dataclass(frozen=True)
class BenchmarkReport:
    rows: int
    duplicate_rate: float
    seed: int
    ram_limit_mb: int
    effective_rss_budget_mb: float
    rss_overhead_note: str
    peak_rss_mb: float
    peak_temp_spill_bytes: int
    scored_pair_count: int
    false_positive_block_pairs: int
    cluster_count: int | None
    hairball_topology_clusters: int
    incremental_matched_count: int
    tombstone_count: int
    golden_export_rows: int
    rows_per_sec: float
    pairs_per_sec: float
    total_duration_s: float
    pipeline_duration_s: float
    skip_cluster: bool
    passed: bool
    stages: list[StageMetric]


@dataclass(frozen=True)
class RunSummary:
    runs: int
    warmup_runs: int
    median_pipeline_duration_s: float
    p95_pipeline_duration_s: float
    min_pipeline_duration_s: float
    max_pipeline_duration_s: float
    median_peak_rss_mb: float
    max_peak_rss_mb: float
    all_passed: bool


class _ResourceMonitor:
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
        rss = int(self._proc.memory_info().rss)
        spill = self._dir_bytes()
        with self._lock:
            self._peak_rss = max(self._peak_rss, rss)
            self._peak_spill = max(self._peak_spill, spill)
            self._stage_peak_rss = max(self._stage_peak_rss, rss)
            self._stage_peak_spill = max(self._stage_peak_spill, spill)

    def reset_stage_peaks(self) -> None:
        with self._lock:
            self._stage_peak_rss = 0
            self._stage_peak_spill = 0
        self.sample()

    def stage_peaks(self) -> tuple[float, int]:
        self.sample()
        with self._lock:
            return round(self._stage_peak_rss / _MIB, 2), int(self._stage_peak_spill)

    def run_peaks(self) -> tuple[float, int]:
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
    n_ent = max(1, round(rows * (1.0 - duplicate_rate)))
    mega = max(2, min(50, rows // 50_000))
    hot = max(4, rows // 250)
    mid = max(20, rows // 25)
    tail = max(100, rows // 4)
    s0, s1, s2, s3 = seed, seed + 1, seed + 2, seed + 3
    fnames = "['Robert','William','John','Katherine','Stephen','Maria','Jose','Elena','David','Sarah','Michael','Sophia','Daniel','Hannah','Lucas','Claire']"
    snames = "['Smith','Miller','Johnson','Garcia','Brown','Wilson','Taylor','Clark','Lewis','Walker','Hall','Young','Allen','King','Wright','Scott']"
    return f"""
        WITH base AS (
            SELECT i AS unique_id,
                CASE WHEN i <= {n_ent} THEN i ELSE ((i - {n_ent} - 1) % {n_ent}) + 1 END AS cluster,
                i > {n_ent} AS is_dup,
                CAST((hash(i, CAST({s0} AS BIGINT)) % 6) AS INTEGER) AS variant,
                CAST((hash(cluster, CAST({s3} AS BIGINT)) % 100) AS INTEGER) AS skew_pct
            FROM range(1, {rows + 1}) t(i)
        ), entities AS (
            SELECT unique_id, cluster, is_dup, variant,
                CASE WHEN skew_pct < 25 THEN list_extract({fnames}, 1 + CAST((hash(cluster, CAST({s0} AS BIGINT)) % 16) AS INTEGER))
                     ELSE list_extract({fnames}, 1 + CAST((hash(cluster, CAST({s0} AS BIGINT)) % 16) AS INTEGER))
                          || chr(97 + CAST(((hash(cluster, CAST({s0} AS BIGINT)) // 16) % 26) AS INTEGER))
                          || chr(97 + CAST(((hash(cluster, CAST({s0} AS BIGINT)) // 416) % 26) AS INTEGER)) END AS fn_base,
                CASE WHEN skew_pct < 25 THEN list_extract({snames}, 1 + CAST((hash(cluster, CAST({s1} AS BIGINT)) % 16) AS INTEGER))
                     ELSE chr(97 + CAST(((hash(cluster, CAST({s1} AS BIGINT)) // 16) % 26) AS INTEGER))
                          || chr(97 + CAST(((hash(cluster, CAST({s1} AS BIGINT)) // 416) % 26) AS INTEGER))
                          || list_extract({snames}, 1 + CAST((hash(cluster, CAST({s1} AS BIGINT)) % 16) AS INTEGER)) END AS sn_base,
                CASE WHEN skew_pct < 25 THEN 1980 + CAST((hash(cluster, CAST({s2} AS BIGINT)) % 10) AS INTEGER)
                     ELSE 1945 + CAST((hash(cluster, CAST({s2} AS BIGINT)) % 60) AS INTEGER) END AS yr_base,
                1 + CAST(((hash(cluster, CAST({s2} AS BIGINT)) // 60) % 12) AS INTEGER) AS mo_base,
                1 + CAST(((hash(cluster, CAST({s2} AS BIGINT)) // 720) % 28) AS INTEGER) AS dy_base,
                CASE WHEN skew_pct < 1 THEN '0' || LPAD(CAST((hash(cluster, CAST({s3} AS BIGINT)) % {mega}) AS VARCHAR), 4, '0')
                     WHEN skew_pct < 15 THEN '1' || LPAD(CAST((hash(cluster, CAST({s3} AS BIGINT)) % {hot}) AS VARCHAR), 6, '0')
                     WHEN skew_pct < 60 THEN '2' || LPAD(CAST((hash(cluster, CAST({s3} AS BIGINT)) % {mid}) AS VARCHAR), 7, '0')
                     ELSE '5' || LPAD(CAST((hash(cluster, CAST({s3} AS BIGINT)) % {tail}) AS VARCHAR), 7, '0') END AS zip_code
            FROM base
        ), perturbed AS (
            SELECT unique_id, cluster, mo_base, dy_base, zip_code,
                CASE WHEN is_dup AND variant = 0 THEN '  ' || replace(upper(fn_base), 'O', '{_FULLWIDTH_O}') || ' '
                     WHEN is_dup AND variant = 1 THEN CASE fn_base WHEN 'Robert' THEN 'Bob' WHEN 'William' THEN 'Bill'
                          WHEN 'John' THEN 'Jon' WHEN 'Katherine' THEN 'Kathy' WHEN 'Stephen' THEN 'Steve' ELSE fn_base || 'a' END
                     WHEN is_dup AND variant = 2 THEN substr(fn_base, 1, 2) || 'x' || substr(fn_base, 4)
                     WHEN NOT is_dup AND variant = 5 AND fn_base = 'Jose' THEN 'Jos\u00e9' ELSE fn_base END AS first_name,
                CASE WHEN is_dup AND variant = 0 THEN ' ' || replace(upper(sn_base), 'S', '{_FULLWIDTH_S}') || '  '
                     WHEN is_dup AND variant = 1 THEN CASE sn_base WHEN 'Smith' THEN 'Smyth' WHEN 'Miller' THEN 'Mueller'
                          WHEN 'Johnson' THEN 'Jonson' ELSE sn_base || 's' END
                     WHEN is_dup AND variant = 3 THEN substr(sn_base, 1, 2) || 'z' || substr(sn_base, 4) ELSE sn_base END AS surname,
                CASE WHEN is_dup AND variant = 4 THEN yr_base + 1 ELSE yr_base END AS dob_year,
                CASE WHEN is_dup AND variant = 5 THEN lower(fn_base) || '_' || lower(sn_base) || CAST(cluster % 997 AS VARCHAR) || '@example.org'
                     WHEN is_dup AND variant = 0 THEN upper(fn_base || '.' || sn_base || CAST(cluster % 997 AS VARCHAR) || '@example.com')
                     ELSE lower(fn_base) || '.' || lower(sn_base) || CAST(cluster % 997 AS VARCHAR) || '@example.com' END AS email
            FROM entities
        )
        SELECT unique_id, first_name, surname,
            CAST(dob_year AS VARCHAR) || '-' || LPAD(CAST(mo_base AS VARCHAR), 2, '0') || '-' || LPAD(CAST(dy_base AS VARCHAR), 2, '0') AS dob,
            dob_year, zip_code, email, cluster
        FROM perturbed
    """  # noqa: S608


def synthesize_benchmark_parquet(
    output_path: Path,
    rows: int,
    *,
    seed: int = 42,
    duplicate_rate: float = 0.30,
    memory_limit_mb: int = 4096,
    temp_dir: Path | None = None,
) -> Path:
    """Synthesize a deterministic realistic entity-resolution Parquet dataset purely in DuckDB SQL with temp spill."""
    if rows < 1:
        raise ValueError(f"rows must be >= 1, got {rows}")
    if not (0.0 <= duplicate_rate < 1.0):
        raise ValueError(f"duplicate_rate must be in [0.0, 1.0), got {duplicate_rate}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    own_temp = temp_dir is None
    eff_temp = Path(tempfile.mkdtemp(prefix="fuse_synth_temp_")) if temp_dir is None else temp_dir.resolve()
    eff_temp.mkdir(parents=True, exist_ok=True)
    mem_str = f"{max(256, memory_limit_mb)}MiB"
    con = duckdb.connect(":memory:")
    try:
        con.execute("PRAGMA autoinstall_known_extensions=false; PRAGMA autoload_known_extensions=false;")
        con.execute(
            f"SET memory_limit = {su.sql_str(mem_str)}; SET temp_directory = {su.sql_str(eff_temp)}; "
            "SET preserve_insertion_order = false;"
        )
        query = _build_synth_query(rows, seed, duplicate_rate)
        con.execute(
            f"COPY ({query}) TO {su.sql_str(output_path.resolve())} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880);"
        )
    finally:
        con.close()
        if own_temp:
            shutil.rmtree(eff_temp, ignore_errors=True)
    return output_path


def _benchmark_macros() -> list[dict[str, Any]]:
    base = [{"type": "nfkc", "params": {}}, {"type": "trim", "params": {}}, {"type": "lowercase", "params": {}}]
    syn = {"type": "synonym_replace", "params": {"category": "bench_names"}}
    nulls = {"type": "null_if", "params": {"values": [""]}}
    dm = {"type": "double_metaphone", "params": {"return_mode": "primary"}}
    specs: tuple[tuple[str, str, list[dict[str, Any]]], ...] = (
        ("first_name", "first_name", [*base, syn, nulls]),
        ("first_name", "first_name_phonetic", [*base, dm]),
        ("surname", "surname", [*base, syn, nulls]),
        ("surname", "surname_soundex", [*base, {"type": "soundex", "params": {}}]),
        ("email", "email", [*base, nulls]),
    )
    return [
        {"id": f"macro_{out}", "name": f"Clean {out}", "input_column": inp, "output_column": out, "steps": steps}
        for inp, out, steps in specs
    ]


def _benchmark_comparisons() -> list[dict[str, Any]]:
    jw = [
        hoist_sentinel_null_level(
            cl.JaroWinklerAtThresholds(c, [0.92, 0.80]).create_comparison_dict("duckdb")
        ).model_dump()
        for c in ("first_name", "surname", "email")
    ]
    ex = [
        hoist_sentinel_null_level(cl.ExactMatch(c).create_comparison_dict("duckdb")).model_dump()
        for c in ("dob", "zip_code", "surname_soundex")
    ]
    return [*jw, *ex]


def _configure_project(store: ProjectStore, ram_limit_mb: int) -> None:
    syn_store = SynonymStore(store)
    for term, canonical in _SYNONYMS:
        syn_store.create_synonym("bench_names", term, canonical, scope="project")
    blocking = [
        {
            "id": "br_zip_dob_year",
            "rule_sql": 'l."zip_code" = r."zip_code" AND l."dob_year" = r."dob_year"',
            "description": "Zip and birth year",
        },
        {
            "id": "br_soundex_zip",
            "rule_sql": 'l."surname_soundex" = r."surname_soundex" AND l."zip_code" = r."zip_code"',
            "description": "Soundex surname and zip",
        },
    ]
    store.write_config(
        {
            **store.read_config(),
            "link_mode": "dedupe",
            "governor_memory_limit_mb": ram_limit_mb,
            "macros": _benchmark_macros(),
            "blocking": blocking,
            "training_rules": [b["rule_sql"] for b in blocking],
            "comparisons": _benchmark_comparisons(),
            "truth_col": "cluster",
            "metablocking": {"enabled": True, "method": "arcs_rcnp", "k": 15, "max_block_size": 400},
            "survivorship": {
                "enabled": True,
                "default_strategy": "fd_mpd",
                "fd_groups": [["zip_code", "dob_year"]],
                "conflict_audit": False,
            },
        }
    )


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


def _run_topology_diagnostics(store: ProjectStore, max_clusters: int = 25) -> int:
    analyzed = 0
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        if not (su.table_exists(cur, "clusters") and su.table_exists(cur, "scored_pairs")):
            return 0
        top_cids = cur.execute(
            "SELECT cluster_id, COUNT(*) AS sz FROM clusters GROUP BY cluster_id HAVING COUNT(*) >= 2 ORDER BY sz DESC LIMIT ?",
            [max_clusters],
        ).fetchall()
        for cid, sz in top_cids:
            edges = cur.execute(
                "SELECT CAST(s.unique_id_l AS VARCHAR), CAST(s.unique_id_r AS VARCHAR), "
                "COALESCE(s.match_probability, 1.0 / (1.0 + POW(2.0, -COALESCE(s.match_weight, 0.0)))) "
                "FROM scored_pairs s "
                "JOIN clusters c1 ON CAST(s.unique_id_l AS VARCHAR) = CAST(c1.unique_id AS VARCHAR) "
                "JOIN clusters c2 ON CAST(s.unique_id_r AS VARCHAR) = CAST(c2.unique_id AS VARCHAR) "
                "WHERE c1.cluster_id = ? AND c2.cluster_id = ? LIMIT 5000",
                [cid, cid],
            ).fetchall()
            if edges:
                compute_cluster_topology_diagnostics(int(sz), [(str(u), str(v), float(p)) for u, v, p in edges])
                analyzed += 1
    return analyzed


def _run_incremental_stage(store: ProjectStore, rows: int, thr: float) -> tuple[int, int]:
    mv = store.get_active_or_latest_model()
    mv_ver = str(mv.version) if mv is not None else "v0001"
    batch_sz = max(6, min(50, rows // 20))
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        sample = cur.execute(
            "SELECT unique_id, first_name, surname, dob, dob_year, zip_code, email FROM norm_bench ORDER BY unique_id LIMIT ?",
            [batch_sz],
        ).fetchall()
        batch = [
            {
                "unique_id": rows + 1000 + idx,
                "first_name": str(r[1] or ""),
                "surname": str(r[2] or ""),
                "dob": str(r[3] or ""),
                "dob_year": int(r[4]) if r[4] is not None else 1980,
                "zip_code": str(r[5] or ""),
                "email": str(r[6] or ""),
            }
            for idx, r in enumerate(sample)
        ]
        if not batch:
            return 0, 0
        res = match_incremental_subgraph(
            con=cur,
            store=store,
            new_records=batch,
            threshold_weight=thr,
            model_version=mv_ver,
            persist=True,
            method="correlation_clustering",
        )
    with store.get_sqlite_session() as sess:
        tombstones = int(sess.scalar(select(func.count()).select_from(ClusterTombstone)) or 0)
    matched = len(res.get("assigned") or []) + len(res.get("bridges_queued") or [])
    return matched, tombstones


def _run_golden_export_stage(store: ProjectStore, export_path: Path) -> int:
    ctx = _make_job_context(
        store,
        "bench_export",
        "export",
        {"export_type": "golden_records", "format": "parquet", "destination_path": str(export_path)},
    )
    out = run_export_job(ctx)
    return int(pq.read_metadata(out).num_rows) if out.is_file() else 0


def _collect_counts(store: ProjectStore, *, skip_cluster: bool) -> tuple[int, int, int | None]:
    scored_pairs = int(store.get_table_count("scored_pairs") or 0)
    fp_pairs = 0
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        if scored_pairs == 0 and su.table_exists(cur, "scored_pairs"):
            row = cur.execute("SELECT COUNT(*) FROM scored_pairs").fetchone()
            scored_pairs = int(row[0]) if row else 0
        if scored_pairs > 0 and su.table_exists(cur, "scored_pairs") and su.table_exists(cur, "src_bench"):
            fp_row = cur.execute(
                "SELECT COUNT(*) FROM scored_pairs s "
                "JOIN src_bench l ON s.unique_id_l = l.unique_id "
                "JOIN src_bench r ON s.unique_id_r = r.unique_id WHERE l.cluster != r.cluster"
            ).fetchone()
            fp_pairs = int(fp_row[0]) if fp_row else 0
        if skip_cluster or not su.table_exists(cur, "clusters"):
            return scored_pairs, fp_pairs, None
        crow = cur.execute("SELECT COUNT(DISTINCT cluster_id) FROM clusters").fetchone()
        return scored_pairs, fp_pairs, (int(crow[0]) if crow else 0)


def _run_extended_stages(
    store: ProjectStore, monitor: _ResourceMonitor, stages: list[StageMetric], project_dir: Path, rows: int, thr: float
) -> tuple[int, int, int, int]:
    topo_box = [0]
    inc_box = [0, 0]
    exp_box = [0]

    def _cluster_and_topo() -> None:
        p = {"auto_threshold": False, "threshold": thr, "truth_col": "cluster", "method": "correlation_clustering"}
        run_cluster_job(_make_job_context(store, "bench_cluster", "cluster", p))
        topo_box[0] = _run_topology_diagnostics(store)

    def _incremental() -> None:
        inc_box[0], inc_box[1] = _run_incremental_stage(store, rows, thr)

    def _export() -> None:
        exp_box[0] = _run_golden_export_stage(store, project_dir / "exports" / "golden_records.parquet")

    _timed_stage(monitor, stages, "cluster", _cluster_and_topo)
    _timed_stage(monitor, stages, "incremental", _incremental)
    _timed_stage(monitor, stages, "export", _export)
    return topo_box[0], inc_box[0], inc_box[1], exp_box[0]


def _run_core_stages(
    store: ProjectStore,
    monitor: _ResourceMonitor,
    stages: list[StageMetric],
    input_pq: Path,
    ram_limit_mb: int,
    seed: int,
) -> float:
    _timed_stage(
        monitor,
        stages,
        "ingest",
        lambda: IngestPipeline(store).ingest_source("bench", input_pq, unique_id_col="unique_id", truth_col="cluster"),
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
        lambda: run_normalize_job(_make_job_context(store, "bench_normalize", "normalize", {"source_name": "bench"})),
    )
    _timed_stage(
        monitor,
        stages,
        "train",
        lambda: run_training_job(
            _make_job_context(store, "bench_train", "train", {"kind": "em", "seed": seed, "applied": True})
        ),
    )
    return _timed_stage(
        monitor,
        stages,
        "predict",
        lambda: run_predict_job(_make_job_context(store, "bench_predict", "predict", {"mode": "full", "seed": seed})),
    )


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
    temp_dir = project_dir / "temp"
    topo_cnt = inc_matched = tombstones = export_rows = 0
    with _ResourceMonitor(temp_dir) as monitor:
        _timed_stage(
            monitor,
            stages,
            "generate",
            lambda: synthesize_benchmark_parquet(
                input_pq,
                rows,
                seed=seed,
                duplicate_rate=duplicate_rate,
                memory_limit_mb=ram_limit_mb,
                temp_dir=temp_dir,
            ),
        )
        with ProjectStore(project_dir, governor=gov) as store:
            store.initialize_layout("bench_10m_scale")
            t_pipe = time.perf_counter()
            predict_s = _run_core_stages(store, monitor, stages, input_pq, ram_limit_mb, seed)
            if not skip_cluster:
                mv = store.get_active_or_latest_model()
                thr = float(mv.threshold_weight) if mv is not None else 2.0
                topo_cnt, inc_matched, tombstones, export_rows = _run_extended_stages(
                    store, monitor, stages, project_dir, rows, thr
                )
            pipeline_s = round(time.perf_counter() - t_pipe, 4)
            scored_pairs, fp_pairs, clusters = _collect_counts(store, skip_cluster=skip_cluster)
        peak_rss_mb, peak_spill = monitor.run_peaks()
    total_s = round(sum(s.duration_s for s in stages), 4)
    budget_mb = round(ram_limit_mb * _RSS_OVERHEAD_MULTIPLIER, 2)
    work_ok = scored_pairs > 0 and (
        skip_cluster or (clusters is not None and clusters > 0 and inc_matched > 0 and export_rows > 0)
    )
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
        false_positive_block_pairs=fp_pairs,
        cluster_count=clusters,
        hairball_topology_clusters=topo_cnt,
        incremental_matched_count=inc_matched,
        tombstone_count=tombstones,
        golden_export_rows=export_rows,
        rows_per_sec=round(rows / max(pipeline_s, 1e-6), 2),
        pairs_per_sec=round(scored_pairs / max(predict_s, 1e-6), 2),
        total_duration_s=total_s,
        pipeline_duration_s=pipeline_s,
        skip_cluster=skip_cluster,
        passed=math.isfinite(peak_rss_mb) and peak_rss_mb <= budget_mb and work_ok,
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
    """Execute one end-to-end FUSE scale benchmark and return structured metrics."""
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


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 4)
    idx = (len(sorted_vals) - 1) * pct
    lo, hi = math.floor(idx), math.ceil(idx)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo), 4)


def run_benchmark_suite(
    *, runs: int = 1, warmup: int = 0, work_dir: Path | None = None, keep_work_dir: bool = False, **kwargs: Any
) -> tuple[list[BenchmarkReport], RunSummary]:
    """Execute optional warmup runs plus N measured runs and aggregate median/p95/range telemetry (Q5)."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    for w_idx in range(warmup):
        w_dir = (work_dir / f"warmup_{w_idx}") if work_dir is not None else None
        run_benchmark(work_dir=w_dir, keep_work_dir=keep_work_dir, **kwargs)
    reports = [
        run_benchmark(
            work_dir=(work_dir / f"run_{i}") if (work_dir is not None and runs > 1) else work_dir,
            keep_work_dir=keep_work_dir,
            **kwargs,
        )
        for i in range(runs)
    ]
    durs = sorted(r.pipeline_duration_s for r in reports)
    rss_vals = [r.peak_rss_mb for r in reports]
    return reports, RunSummary(
        runs=runs,
        warmup_runs=warmup,
        median_pipeline_duration_s=round(float(statistics.median(durs)), 4),
        p95_pipeline_duration_s=_percentile(durs, 0.95),
        min_pipeline_duration_s=round(durs[0], 4),
        max_pipeline_duration_s=round(durs[-1], 4),
        median_peak_rss_mb=round(float(statistics.median(rss_vals)), 2),
        max_peak_rss_mb=round(max(rss_vals), 2),
        all_passed=all(r.passed for r in reports),
    )


def _format_table(report: BenchmarkReport, summary: RunSummary | None = None) -> str:
    lines = [
        f"FUSE Scale Benchmark ({report.rows:,} rows | RAM limit={report.ram_limit_mb} MiB | 1.35x budget={report.effective_rss_budget_mb:.1f} MiB)",
        f"{'Stage':<12} {'Time (s)':>10} {'Peak RSS (MiB)':>16} {'Temp Spill (MiB)':>18}",
        "-" * 60,
        *(
            f"{st.stage:<12} {st.duration_s:>10.3f} {st.peak_rss_mb:>16.2f} {st.peak_temp_spill_bytes / _MIB:>18.2f}"
            for st in report.stages
        ),
        "-" * 60,
        f"Pipeline: {report.pipeline_duration_s:.3f}s ({report.rows_per_sec:,.1f} rows/s) | Pairs: {report.scored_pair_count:,} (FP: {report.false_positive_block_pairs:,}, {report.pairs_per_sec:,.1f} pairs/s)",
        f"Clusters: {report.cluster_count if report.cluster_count is not None else 'skipped'} (topo={report.hairball_topology_clusters}) | Inc: {report.incremental_matched_count} (tombstones={report.tombstone_count}) | Golden: {report.golden_export_rows}",
        f"Peak RSS: {report.peak_rss_mb:.2f} MiB | Status: {'PASS' if report.passed else 'FAIL'}",
    ]
    if summary is not None and summary.runs > 1:
        lines.append(
            f"Suite ({summary.runs} runs, {summary.warmup_runs} warmup): "
            f"p50={summary.median_pipeline_duration_s:.3f}s p95={summary.p95_pipeline_duration_s:.3f}s "
            f"range=[{summary.min_pipeline_duration_s:.3f}s, {summary.max_pipeline_duration_s:.3f}s] "
            f"RSS p50={summary.median_peak_rss_mb:.2f} MiB max={summary.max_peak_rss_mb:.2f} MiB"
        )
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Realistic constrained-RAM scale benchmark for FUSE.")
    p.add_argument("--rows", type=int, default=10_000_000, help="Number of synthetic rows (default: 10000000)")
    p.add_argument("--ram-limit-mb", type=int, default=4096, help="DuckDB/governor memory limit in MiB (default: 4096)")
    p.add_argument("--work-dir", type=Path, default=None, help="Working directory (defaults to temp dir)")
    p.add_argument("--keep-work-dir", action="store_true", help="Keep auto-created temp work directory")
    p.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON benchmark report")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    p.add_argument("--duplicate-rate", type=float, default=0.30, help="Fraction of duplicate records in [0, 1)")
    p.add_argument("--skip-cluster", action="store_true", help="Skip clustering, incremental, and export stages")
    p.add_argument("--runs", type=int, default=1, help="Number of measured benchmark runs (default: 1)")
    p.add_argument("--warmup", type=int, default=0, help="Number of discarded warmup runs (default: 0)")
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the FUSE constrained-RAM scale benchmark."""
    args = _parse_args(argv)
    reports, summary = run_benchmark_suite(
        runs=args.runs,
        warmup=args.warmup,
        rows=args.rows,
        ram_limit_mb=args.ram_limit_mb,
        work_dir=args.work_dir,
        keep_work_dir=args.keep_work_dir,
        seed=args.seed,
        duplicate_rate=args.duplicate_rate,
        skip_cluster=args.skip_cluster,
    )
    primary = reports[-1]
    print(_format_table(primary, summary))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(primary)
        if args.runs > 1 or args.warmup > 0:
            payload["summary"] = asdict(summary)
            payload["all_runs"] = [asdict(r) for r in reports]
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if summary.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
