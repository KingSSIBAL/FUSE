import os
import shutil
from collections import namedtuple
from contextlib import suppress
from dataclasses import make_dataclass as _md
from pathlib import Path
from tempfile import gettempdir
from time import gmtime, perf_counter, strftime
from typing import Any

import psutil

LOW_MEMORY_THRESHOLD_BYTES, MIN_DUCKDB_MEMORY_BYTES = 600 << 20, 256 << 20
MemoryInfo = namedtuple("MemoryInfo", "total_bytes available_bytes")
_SRF = "cpu_percent ram_total_bytes ram_used_bytes ram_available_bytes "
_SRF += "duckdb_memory_usage_bytes duckdb_memory_limit_bytes process_rss_bytes"
SystemResources: Any = namedtuple("SystemResources", _SRF, defaults=(0,))  # type: ignore[misc]
CalibrationResult = _md("CR", ("pairs_per_sec", "bytes_per_pair", "duration_ms", "calibrated_at"))


def _s(fn: Any, fb: Any = 0) -> Any:
    with suppress(Exception):
        return fn()
    return fb


class MemoryGovernor:
    _cal: Any = None

    def __init__(self, override_mem_limit: Any = None, override_threads: Any = None) -> None:
        self.override_mem_limit, self.override_threads = override_mem_limit, override_threads

    @staticmethod
    def get_memory_info() -> MemoryInfo:
        v = _s(psutil.virtual_memory, None)
        return MemoryInfo(int(v.total), int(v.available)) if v else MemoryInfo(8 << 30, 4 << 30)

    def get_cpu_percent(self) -> float:
        return round(max(0.0, min(100.0, float(psutil.cpu_percent(interval=None)))), 1)

    def get_process_rss_bytes(self) -> int:
        return int(_s(lambda: psutil.Process().memory_info().rss))

    def get_duckdb_memory_usage(self, con: Any = None) -> int:
        q = "SELECT COALESCE(SUM(memory_usage_bytes),0) FROM duckdb_memory()"
        return int(_s(lambda: (con.execute(q).fetchone() or [0])[0]) or 0) if con else 0

    def get_system_resources(self, duckdb_con: Any = None) -> Any:
        t, a, u = *self.get_memory_info(), self.get_duckdb_memory_usage(duckdb_con)
        lim, r = self.calculate_duckdb_memory_limit(), self.get_process_rss_bytes()
        return SystemResources(self.get_cpu_percent(), t, max(0, t - a), a, u, lim, r)  # type: ignore[call-arg]

    def calibrate_hardware(self, con: Any = None, sample_pairs: int = 10000, **kw: Any) -> Any:
        if not kw.get("force") and con is None and MemoryGovernor._cal:
            return MemoryGovernor._cal
        b = con or __import__("duckdb").connect()
        try:
            if con is None:
                b.execute("PRAGMA autoinstall_known_extensions=false; PRAGMA autoload_known_extensions=false;")
            n, t0 = max(1000, sample_pairs), perf_counter()
            b.execute(f"SELECT AVG(jaro_winkler_similarity('a'||range,'b')) FROM range({n})")  # noqa: S608
            p = round(min(5e6, max(5e3, n / (dt := max(1e-4, perf_counter() - t0)))), 1)
            r = CalibrationResult(p, 48.0, round(dt * 1e3, 2), strftime("%Y-%m-%dT%H:%M:%SZ", gmtime()))
            MemoryGovernor._cal = r if con is None else MemoryGovernor._cal
            return r
        finally:
            if con is None:
                b.close()

    def is_low_memory(self, threshold_bytes: int = LOW_MEMORY_THRESHOLD_BYTES) -> bool:
        return bool(self.get_memory_info().available_bytes < threshold_bytes)

    def calculate_duckdb_memory_limit(self) -> int:
        t, a, m = *self.get_memory_info(), self.override_mem_limit
        return (
            max(MIN_DUCKDB_MEMORY_BYTES, int(m))
            if m is not None
            else max(MIN_DUCKDB_MEMORY_BYTES, min(int(0.45 * a), t - (1536 << 20)))
        )

    def calculate_threads(self) -> int:
        if self.override_threads is not None:
            return max(1, int(self.override_threads))
        cpu_count = max(1, os.cpu_count() or 1)
        mem_limit_bytes = self.calculate_duckdb_memory_limit()
        return min(cpu_count, max(1, mem_limit_bytes // (384 << 20)))

    def format_bytes_for_duckdb(self, byte_count: int) -> str:
        return f"{byte_count / 2**30:.2f}GiB" if byte_count >= 2**30 else f"{byte_count >> 20}MiB"

    def get_disk_free_bytes(self, p: str) -> int:
        a = next((x for x in [Path(p).resolve(), *Path(p).resolve().parents] if x.exists()), p)
        return int(_s(lambda: shutil.disk_usage(str(a))[2], 10 << 30))

    def resolve_temp_directory(self, project_temp: Path, estimated_spill_bytes: int = 0) -> Any:
        f, fb = self.get_disk_free_bytes(str(project_temp)), Path(gettempdir()) / "fused_temp"
        if f < estimated_spill_bytes + (2 << 30) and (ff := self.get_disk_free_bytes(str(fb))) > f:
            f, project_temp = ff, fb
        return project_temp, max(256 << 20, f - (2 << 30))
