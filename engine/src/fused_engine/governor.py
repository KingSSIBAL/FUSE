"""System resource telemetry, hardware calibration, and DuckDB memory/thread governance."""

from __future__ import annotations

import math
import os
import shutil
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import gettempdir
from time import gmtime, perf_counter, strftime
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import psutil

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import duckdb

LOW_MEMORY_THRESHOLD_BYTES: int = 600 << 20
MIN_DUCKDB_MEMORY_BYTES: int = 256 << 20
DEFAULT_BYTES_PER_PAIR: float = 80.0
DEFAULT_PAIRS_PER_SEC: float = 10_000.0


def _positive_finite_float(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    with suppress(TypeError, ValueError):
        val = float(raw)
        if math.isfinite(val) and val > 0.0:
            return val
    return None


class MemoryInfo(NamedTuple):
    total_bytes: int
    available_bytes: int


class SystemResources(NamedTuple):
    cpu_percent: float
    ram_total_bytes: int
    ram_used_bytes: int
    ram_available_bytes: int
    duckdb_memory_usage_bytes: int
    duckdb_memory_limit_bytes: int
    process_rss_bytes: int = 0


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    pairs_per_sec: float
    bytes_per_pair: float
    duration_ms: float
    calibrated_at: str


def _safe_call[T](fn: Callable[[], T], fallback: T) -> T:
    with suppress(Exception):
        return fn()
    return fallback


class MemoryGovernor:
    _cal: ClassVar[CalibrationResult | None] = None

    def __init__(self, override_mem_limit: int | None = None, override_threads: int | None = None) -> None:
        self.override_mem_limit = override_mem_limit
        self.override_threads = override_threads

    @staticmethod
    def get_memory_info() -> MemoryInfo:
        vm = _safe_call(psutil.virtual_memory, None)
        if vm is None:
            return MemoryInfo(8 << 30, 4 << 30)
        return MemoryInfo(int(vm.total), int(vm.available))

    def get_cpu_percent(self) -> float:
        return round(max(0.0, min(100.0, float(psutil.cpu_percent(interval=None)))), 1)

    def get_process_rss_bytes(self) -> int:
        return int(_safe_call(lambda: int(psutil.Process().memory_info().rss), 0))

    def get_duckdb_memory_usage(self, con: duckdb.DuckDBPyConnection | None = None) -> int:
        if con is None:
            return 0
        query = "SELECT COALESCE(SUM(memory_usage_bytes),0) FROM duckdb_memory()"
        raw = _safe_call(lambda: (con.execute(query).fetchone() or (0,))[0], 0)
        return int(raw or 0)

    def get_system_resources(self, duckdb_con: duckdb.DuckDBPyConnection | None = None) -> SystemResources:
        total, available = self.get_memory_info()
        used_duckdb = self.get_duckdb_memory_usage(duckdb_con)
        limit = self.calculate_duckdb_memory_limit()
        rss = self.get_process_rss_bytes()
        return SystemResources(
            cpu_percent=self.get_cpu_percent(),
            ram_total_bytes=total,
            ram_used_bytes=max(0, total - available),
            ram_available_bytes=available,
            duckdb_memory_usage_bytes=used_duckdb,
            duckdb_memory_limit_bytes=limit,
            process_rss_bytes=rss,
        )

    def calibrate_hardware(
        self, con: duckdb.DuckDBPyConnection | None = None, sample_pairs: int = 10000, *, force: bool = False
    ) -> CalibrationResult:
        if not force and con is None and MemoryGovernor._cal is not None:
            return MemoryGovernor._cal
        import duckdb

        conn = con if con is not None else duckdb.connect()
        try:
            if con is None:
                conn.execute("PRAGMA autoinstall_known_extensions=false; PRAGMA autoload_known_extensions=false;")
            n = max(1000, sample_pairs)
            t0 = perf_counter()
            conn.execute(f"SELECT AVG(jaro_winkler_similarity('a'||range,'b')) FROM range({n})")  # noqa: S608
            dt = max(1e-4, perf_counter() - t0)
            pairs_per_sec = round(min(5e6, max(5e3, n / dt)), 1)
            result = CalibrationResult(
                pairs_per_sec=pairs_per_sec,
                bytes_per_pair=48.0,
                duration_ms=round(dt * 1e3, 2),
                calibrated_at=strftime("%Y-%m-%dT%H:%M:%SZ", gmtime()),
            )
            if con is None:
                MemoryGovernor._cal = result
            return result
        finally:
            if con is None:
                conn.close()

    def resolve_calibration_rates(
        self,
        persisted: Mapping[str, Any] | None = None,
        *,
        default_bytes_per_pair: float = DEFAULT_BYTES_PER_PAIR,
        default_pairs_per_sec: float = DEFAULT_PAIRS_PER_SEC,
    ) -> tuple[float, float]:
        bpp = _positive_finite_float(persisted.get("bytes_per_pair")) if persisted else None
        pps = _positive_finite_float(persisted.get("pairs_per_sec")) if persisted else None
        if bpp is None or pps is None:
            cal = _safe_call(self.calibrate_hardware, None)
            if cal is not None:
                bpp = bpp if bpp is not None else _positive_finite_float(cal.bytes_per_pair)
                pps = pps if pps is not None else _positive_finite_float(cal.pairs_per_sec)
        return (bpp if bpp is not None else default_bytes_per_pair, pps if pps is not None else default_pairs_per_sec)

    def is_low_memory(self, threshold_bytes: int = LOW_MEMORY_THRESHOLD_BYTES) -> bool:
        return bool(self.get_memory_info().available_bytes < threshold_bytes)

    def calculate_duckdb_memory_limit(self) -> int:
        total, available = self.get_memory_info()
        if self.override_mem_limit is not None:
            return max(MIN_DUCKDB_MEMORY_BYTES, int(self.override_mem_limit))
        return max(MIN_DUCKDB_MEMORY_BYTES, min(int(0.45 * available), total - (1536 << 20)))

    def calculate_threads(self) -> int:
        if self.override_threads is not None:
            return max(1, int(self.override_threads))
        cpu_count = max(1, os.cpu_count() or 1)
        mem_limit_bytes = self.calculate_duckdb_memory_limit()
        return min(cpu_count, max(1, mem_limit_bytes // (384 << 20)))

    def format_bytes_for_duckdb(self, byte_count: int) -> str:
        return f"{byte_count / 2**30:.2f}GiB" if byte_count >= 2**30 else f"{byte_count >> 20}MiB"

    def get_disk_free_bytes(self, p: str) -> int:
        resolved = Path(p).resolve()
        anchor = next((cand for cand in (resolved, *resolved.parents) if cand.exists()), p)
        return int(_safe_call(lambda: shutil.disk_usage(str(anchor))[2], 10 << 30))

    def resolve_temp_directory(self, project_temp: Path, estimated_spill_bytes: int = 0) -> tuple[Path, int]:
        free_bytes = self.get_disk_free_bytes(str(project_temp))
        fallback_dir = Path(gettempdir()) / "fused_temp"
        if free_bytes < estimated_spill_bytes + (2 << 30):
            fallback_free = self.get_disk_free_bytes(str(fallback_dir))
            if fallback_free > free_bytes:
                free_bytes = fallback_free
                project_temp = fallback_dir
        return project_temp, max(256 << 20, free_bytes - (2 << 30))
