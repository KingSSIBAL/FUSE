"""Unit tests for F-024 JobContext Protocol, F-028 governor types, F-047 logging handler, and schema split parity."""

from __future__ import annotations

import dataclasses
import io
import logging
import threading

import pytest

from fused_engine.governor import CalibrationResult, MemoryGovernor, MemoryInfo, SystemResources
from fused_engine.jobs.context import JobContext as ConcreteJobContext
from fused_engine.logging import configure_logging
from fused_engine.schemas import JobContext as SchemaJobContext
from fused_engine.schemas import clusters_outputs, evaluation, review_outputs, review_workflow
from fused_engine.storage.store import ProjectStore


def test_f028_governor_typed_records_and_immutability() -> None:
    """Verify MemoryInfo, SystemResources defaults, and frozen slotted CalibrationResult."""
    mi = MemoryInfo(total_bytes=8_000_000_000, available_bytes=4_000_000_000)
    assert (mi.total_bytes, mi.available_bytes) == (8_000_000_000, 4_000_000_000)

    sr = SystemResources(12.5, 100, 40, 60, 10, 50)
    assert sr.process_rss_bytes == 0
    assert sr.cpu_percent == 12.5

    cal = CalibrationResult(
        pairs_per_sec=100_000.0, bytes_per_pair=48.0, duration_ms=10.5, calibrated_at="2026-01-01T00:00:00Z"
    )
    assert dataclasses.asdict(cal)["pairs_per_sec"] == 100_000.0
    assert hasattr(CalibrationResult, "__slots__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cal.pairs_per_sec = 1.0  # type: ignore[misc]

    gov = MemoryGovernor(override_mem_limit=512 << 20, override_threads=2)
    res = gov.get_system_resources()
    assert isinstance(res, SystemResources)
    assert res.duckdb_memory_limit_bytes == 512 << 20


def test_f024_job_context_protocol_matches_concrete_job_context() -> None:
    """Verify concrete jobs.context.JobContext structurally satisfies schemas.JobContext Protocol."""

    def _accept_protocol(ctx: SchemaJobContext) -> str:
        return ctx.job_id

    with ProjectStore(":memory:", in_memory=True) as st:
        st.initialize_layout("ProtoTest")
        real_ctx = ConcreteJobContext(
            job_id="job-proto-1", kind="test", params={"k": "v"}, store=st, cancel_flag=threading.Event()
        )
        assert _accept_protocol(real_ctx) == "job-proto-1"
        assert real_ctx.active_cursor_count == 0
        assert "job_id" in getattr(SchemaJobContext, "__annotations__", {})


def test_f047_and_schema_split_barrel_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify StreamHandler[TextIO] stderr logging works at runtime and review_outputs re-exports all split DTOs."""
    buf = io.StringIO()
    monkeypatch.setattr("sys.stderr", buf)
    configure_logging(log_path=None, log_level="info")
    logging.getLogger("fused_engine.test_f047").info("typed-stderr-ok")
    assert "typed-stderr-ok" in buf.getvalue()

    for mod in (review_workflow, evaluation, clusters_outputs):
        for name, obj in vars(mod).items():
            if not name.startswith("_") and getattr(obj, "__module__", "") == mod.__name__:
                assert getattr(review_outputs, name) is obj


def test_governor_calibration_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill boundary mutants in MemoryGovernor.resolve_calibration_rates."""
    gov = MemoryGovernor(override_mem_limit=512 << 20, override_threads=2)
    cal_calls = 0

    def _fake_cal() -> CalibrationResult:
        nonlocal cal_calls
        cal_calls += 1
        return CalibrationResult(
            pairs_per_sec=120_000.0, bytes_per_pair=52.0, duration_ms=1.0, calibrated_at="2026-01-01T00:00:00Z"
        )

    monkeypatch.setattr(gov, "calibrate_hardware", _fake_cal)

    # Negative and bool values are rejected; zero is NOT strictly positive -> must fall back to calibrate_hardware()
    assert gov.resolve_calibration_rates({"bytes_per_pair": -5.0, "pairs_per_sec": True}) == (52.0, 120_000.0)
    assert cal_calls == 1
    assert gov.resolve_calibration_rates({"bytes_per_pair": 0.0, "pairs_per_sec": 0.0}) == (52.0, 120_000.0)
    assert cal_calls == 2

    # Partial calibration: missing pairs_per_sec keeps bytes_per_pair and calibrates pairs_per_sec
    assert gov.resolve_calibration_rates({"bytes_per_pair": 60.0}) == (60.0, 120_000.0)
    assert cal_calls == 3

    # Partial calibration: missing bytes_per_pair keeps pairs_per_sec and calibrates bytes_per_pair
    assert gov.resolve_calibration_rates({"pairs_per_sec": 75_000.0}) == (52.0, 75_000.0)
    assert cal_calls == 4

    # Both valid -> calibrate_hardware() MUST NOT run; fractional positive (0.5) is accepted (> 0.0, kills > 1.0)
    assert gov.resolve_calibration_rates({"bytes_per_pair": 0.5, "pairs_per_sec": 0.5}) == (0.5, 0.5)
    assert gov.resolve_calibration_rates({"bytes_per_pair": 64.0, "pairs_per_sec": 80_000.0}) == (64.0, 80_000.0)
    assert cal_calls == 4

    # When calibrate_hardware() raises, default constants (80.0, 10_000.0) are returned
    monkeypatch.setattr(gov, "calibrate_hardware", lambda: (_ for _ in ()).throw(RuntimeError("cal_fail")))
    assert gov.resolve_calibration_rates(None) == (80.0, 10_000.0)


def test_project_config_upcast_edges(tmp_path: pytest.TempPathFactory) -> None:
    """Kill boundary mutants in ProjectConfigV1 models and upcast_project_config."""
    from pathlib import Path

    from pydantic import ValidationError

    from fused_engine.schemas.project_config import (
        LttConfig,
        MetablockingConfig,
        ProjectConfigV1,
        SurvivorshipConfig,
        upcast_project_config,
    )

    mb = MetablockingConfig()
    assert mb.k == 15
    assert mb.max_block_size == 400
    assert LttConfig().alpha == pytest.approx(0.05)
    assert SurvivorshipConfig().conflict_audit is True
    assert ProjectConfigV1().seed == 42
    with pytest.raises(ValidationError):
        MetablockingConfig(k=501)
    with pytest.raises(ValidationError):
        MetablockingConfig(max_block_size=1)
    with pytest.raises(ValidationError):
        LttConfig(alpha=1.0)
    with pytest.raises(ValidationError):
        ProjectConfigV1(seed=-1)

    for ok_ver in ("0.3", "0.4.0", "0.5.0"):
        assert upcast_project_config({"schema_version": ok_ver}).schema_version == "1.0.0"

    for bad_ver in ("0", "0.3.1.2", "1.3.0", "0.2.0", "0.\uff13.0", "0.a.0"):
        with pytest.raises(ValueError, match="Unsupported project config schema_version"):
            upcast_project_config({"schema_version": bad_ver})

    proj = Path(str(tmp_path)) / "proj"
    src_file = proj / "sources" / "a.parquet"
    src_file.parent.mkdir(parents=True)
    src_file.write_bytes(b"PAR1")
    # Non-dict item in sources must continue (not break) so Pydantic validates subsequent entries too
    with pytest.raises(ValidationError) as exc_info:
        upcast_project_config(
            {"schema_version": "0.5.0", "sources": ["non_dict_entry", {"unknown_bad_key": 1}]}, project_dir=proj
        )
    locs = {err["loc"][:2] for err in exc_info.value.errors()}
    assert ("sources", 0) in locs
    assert ("sources", 1) in locs

    up = upcast_project_config(
        {"schema_version": "0.5.0", "sources": [{"name": "a", "path": str(src_file)}]}, project_dir=proj
    )
    assert up.sources[0].path == "sources/a.parquet"


def test_governor_calibrate_hardware_clamps_and_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill arithmetic/clamping mutants in MemoryGovernor.calibrate_hardware()."""
    from fused_engine import governor as gov_mod

    gov = MemoryGovernor(override_mem_limit=512 << 20, override_threads=2)
    ticks = iter([10.0, 10.002, 20.0, 30.0, 40.0, 40.000001])
    monkeypatch.setattr(gov_mod, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(MemoryGovernor, "_cal", None)

    mid = gov.calibrate_hardware(sample_pairs=1000, force=True)
    assert mid.pairs_per_sec == pytest.approx(500_000.0)
    assert mid.bytes_per_pair == pytest.approx(48.0)
    assert mid.duration_ms == pytest.approx(2.0)

    low = gov.calibrate_hardware(sample_pairs=1000, force=True)
    assert low.pairs_per_sec == pytest.approx(5_000.0)
    assert low.duration_ms == pytest.approx(10_000.0)

    high = gov.calibrate_hardware(sample_pairs=1000, force=True)
    assert high.pairs_per_sec == pytest.approx(5_000_000.0)
