"""1D slice blocking, uniform 2M-pair Arrow partitioning, and skinny chunked scoring."""

from __future__ import annotations

import contextlib
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from fused_engine import sqlutil as su
from fused_engine.predict.preflight import (
    _PROGRESS_TOTAL,
    BLOCKING_PARTITION_SIZE,
    PARTITION_ARROW_BATCH_SIZE,
    _part_sort_key,
    _pkg_attr,
    _valid_parquet_files,
)
from fused_engine.splink_layer import predict as _sp

if TYPE_CHECKING:
    from collections.abc import Sequence

    import duckdb

    from fused_engine.schemas import JobContext
    from fused_engine.splink_layer.predict import Linker


def _cached_block_files(
    ctx: JobContext | None, is_1d: bool, tot_r: int, skey: str, ckey: str, target: Path, parts: list[Path]
) -> list[Path] | None:
    if ctx is None:
        return None
    ctx.check_cancelled()
    if not (ctx.is_checkpoint_done("block_slice", skey) if tot_r == 1 else ctx.is_checkpoint_done("block", ckey)):
        return None
    has_parts = bool(parts and all(p.is_file() and p.stat().st_size > 0 for p in parts))
    t_ok = target.is_file() and target.stat().st_size > 0 and su.is_valid_parquet(target)
    return parts if (is_1d and has_parts) else ([target] if t_ok else (parts if has_parts else None))


@dataclass
class _PartitionWriterState:
    out_path: Path
    slice_idx: int | str
    psize: int
    schema: Any
    pfiles: list[Path]
    writer: pq.ParquetWriter | None = None
    pt: Path | None = None
    pp: Path | None = None
    part_idx: int = 0
    written: int = 0

    def write_slice(self, batch: Any) -> None:
        if self.writer is None:
            self.part_idx += 1
            self.written = 0
            self.pp = self.out_path / f"blocked_slice_{self.slice_idx}_part_{self.part_idx}.parquet"
            self.pt = (
                self.out_path
                / f"blocked_slice_{self.slice_idx}_part_{self.part_idx}.tmp_{uuid.uuid4().hex[:8]}.parquet"
            )
            self.writer = pq.ParquetWriter(self.pt, self.schema, compression="ZSTD")
        self.writer.write_batch(batch, row_group_size=122880)
        self.written += int(batch.num_rows)
        if self.written >= self.psize:
            self.flush()

    def flush(self) -> None:
        if self.writer is None or self.pt is None or self.pp is None:
            return
        self.writer.close()
        self.writer = None
        su.replace_atomic(self.pt, self.pp)
        self.pfiles.append(self.pp)
        self.pt = self.pp = None

    def abort(self, target: Path) -> None:
        if self.writer is not None:
            with contextlib.suppress(Exception):
                self.writer.close()
            self.writer = None
        for f in [self.pt, *self.pfiles, target] if self.pt is not None else [*self.pfiles, target]:
            with contextlib.suppress(OSError):
                f.unlink(missing_ok=True)


def _write_slice_partitions(
    target: Path, out_path: Path, slice_idx: int | str, psize: int, ctx: JobContext | None
) -> list[Path]:
    pfiles: list[Path] = []
    state: _PartitionWriterState | None = None
    arrow_batch = int(_pkg_attr("PARTITION_ARROW_BATCH_SIZE", PARTITION_ARROW_BATCH_SIZE))
    batch_cap = max(1, min(psize, arrow_batch))
    try:
        with pq.ParquetFile(target) as pf:
            state = _PartitionWriterState(out_path, slice_idx, psize, pf.schema_arrow, pfiles)
            for batch in pf.iter_batches(batch_size=batch_cap):
                offset = 0
                while offset < batch.num_rows:
                    if ctx is not None:
                        ctx.check_cancelled()
                    take = min(batch.num_rows - offset, psize - (state.written if state.writer is not None else 0))
                    state.write_slice(batch.slice(offset, take))
                    offset += take
            state.flush()
    except Exception:
        if state is not None:
            state.abort(target)
        else:
            with contextlib.suppress(OSError):
                target.unlink(missing_ok=True)
        raise
    with contextlib.suppress(OSError):
        target.unlink(missing_ok=True)
    return pfiles


def _block_grid(
    num_chunks: int, left_chunk: tuple[int, int] | None, right_chunk: tuple[int, int] | None
) -> tuple[list[tuple[int, int, int, int]], bool]:
    tot = max(1, num_chunks)
    if left_chunk and right_chunk:
        return [(left_chunk[0], left_chunk[1], right_chunk[0], right_chunk[1])], False
    if left_chunk:
        return [(left_chunk[0], left_chunk[1], 1, 1)], False
    return [(i, tot, 1, 1) for i in range(1, tot + 1)], True


def _record_block_slice_ckpt(
    ctx: JobContext | None, tot_r: int, skey: str, ckey: str, path: Path, rows: int, dur: int
) -> None:
    if ctx is None:
        return
    if tot_r == 1:
        ctx.record_checkpoint("block_slice", skey, str(path), rows, dur)
    ctx.record_checkpoint("block", ckey, str(path), rows, dur)


def _report_stage_progress(
    ctx: JobContext | None, done: int, total: int, lo: int, hi: int, *, rows_out: int | None = None
) -> None:
    if ctx is None or total <= 0:
        return
    units = lo + round((hi - lo) * min(1.0, max(0.0, done / total)))
    ctx.report_progress(units, _PROGRESS_TOTAL, rows_out=rows_out)


def _clean_stale_slice_parts(out_path: Path, slice_tag: str, raw_parts: Sequence[Path]) -> None:
    for stale_p in (*raw_parts, *out_path.glob(f"blocked_slice_{slice_tag}_part_*.tmp_*")):
        if stale_p.is_file():
            with contextlib.suppress(OSError):
                stale_p.unlink(missing_ok=True)


def _block_single_slice(
    out_path: Path,
    slice_tup: tuple[int, int, int, int],
    is_1d: bool,
    psize: int,
    linker: Linker,
    ctx: JobContext | None,
    *,
    slice_pos: int = 1,
    total_slices: int = 1,
) -> list[Path]:
    i, tot_l, j, tot_r = slice_tup
    ckey = f"{i}_{j}"
    skey = f"slice_{i}_of_{tot_l}"
    slice_tag = str(i) if tot_r == 1 else f"{i}_{j}"
    target = out_path / f"blocked_{i}_{j}.parquet"
    raw_parts = list(out_path.glob(f"blocked_slice_{slice_tag}_part_*.parquet"))
    parts = sorted(_valid_parquet_files(raw_parts), key=_part_sort_key)
    if (cached := _cached_block_files(ctx, is_1d, tot_r, skey, ckey, target, parts)) is not None:
        _report_stage_progress(ctx, slice_pos, total_slices, 100, 500)
        return cached
    _clean_stale_slice_parts(out_path, slice_tag, raw_parts)
    t0 = time.perf_counter()
    _sp.compute_blocked_pairs_for_chunk(
        linker=linker, left_chunk=(i, tot_l), right_chunk=(j, tot_r), output_path=target, overwrite=True
    )
    num_rows = pq.read_metadata(target).num_rows
    dur = int((time.perf_counter() - t0) * 1000)
    if num_rows > psize:
        pfiles = _write_slice_partitions(target, out_path, slice_tag, psize, ctx)
        _report_stage_progress(ctx, slice_pos, total_slices, 100, 500, rows_out=num_rows)
        _record_block_slice_ckpt(ctx, tot_r, skey, ckey, out_path, num_rows, dur)
        return pfiles
    if is_1d and target != (p1 := out_path / f"blocked_slice_{i}_part_1.parquet"):
        su.replace_atomic(target, p1)
        target = p1
    _report_stage_progress(ctx, slice_pos, total_slices, 100, 500, rows_out=num_rows)
    _record_block_slice_ckpt(ctx, tot_r, skey, ckey, target, num_rows, dur)
    return [target]


def block_pairs_chunked(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    output_dir: Path | str,
    num_chunks: int = 1,
    left_chunk: tuple[int, int] | None = None,
    right_chunk: tuple[int, int] | None = None,
    linker: Linker | None = None,
    ctx: JobContext | None = None,
    rules: Sequence[Any] | None = None,
    *,
    chunk_size: int | None = None,
) -> list[Path]:
    del con, table_name, rules
    if linker is None:
        raise ValueError("Splink Linker is required")
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    default_psize = int(_pkg_attr("BLOCKING_PARTITION_SIZE", BLOCKING_PARTITION_SIZE))
    psize = max(1, int(chunk_size)) if chunk_size is not None else default_psize
    grid, is_1d = _block_grid(num_chunks, left_chunk, right_chunk)
    total_slices = len(grid)
    chunk_files: list[Path] = []
    for slice_pos, slice_tup in enumerate(grid, start=1):
        chunk_files.extend(
            _block_single_slice(
                out_path, slice_tup, is_1d, psize, linker, ctx, slice_pos=slice_pos, total_slices=total_slices
            )
        )
    return chunk_files


def _resolve_blocked_inputs(blocked_dir: Path | str, blocked_files: Sequence[Path | str] | None) -> list[Path]:
    if blocked_files is not None:
        return [p for f in blocked_files if (p := Path(f).resolve()).is_file() and su.is_valid_parquet(p)]
    bi = Path(blocked_dir).resolve()
    if bi.is_file():
        return [bi]
    return sorted(_valid_parquet_files(bi.glob("*.parquet")), key=_part_sort_key)


def _is_score_chunk_cached(ctx: JobContext | None, target: Path, ckey: str, b_path: Path) -> bool:
    if ctx is None:
        return False
    ctx.check_cancelled()
    done = ctx.is_checkpoint_done("score_chunk", target.name) or ctx.is_checkpoint_done("score", ckey)
    if not (done and target.is_file()):
        return False
    t_stat = target.stat()
    return t_stat.st_size > 0 and t_stat.st_mtime_ns >= b_path.stat().st_mtime_ns and su.is_valid_parquet(target)


def score_pairs_chunked(
    con: duckdb.DuckDBPyConnection,
    blocked_dir: Path | str,
    output_dir: Path | str,
    linker: Linker | None = None,
    threshold_match_weight: float = -8.0,
    ctx: JobContext | None = None,
    *,
    blocked_files: Sequence[Path | str] | None = None,
) -> list[Path]:
    del con
    if linker is None:
        raise ValueError("Splink Linker is required")
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    resolved = _resolve_blocked_inputs(blocked_dir, blocked_files)
    if not resolved:
        _report_stage_progress(ctx, 1, 1, 500, 900)
        return []
    total_chunks = len(resolved)
    scored: list[Path] = []
    for idx, b_path in enumerate(resolved, start=1):
        ckey = b_path.stem.removeprefix("blocked_")
        target = out_path / f"scored_{ckey}.parquet"
        if _is_score_chunk_cached(ctx, target, ckey, b_path):
            _report_stage_progress(ctx, idx, total_chunks, 500, 900)
            scored.append(target)
            continue
        t0 = time.perf_counter()
        _sp.score_blocked_pairs_chunk(
            linker=linker,
            blocked_pairs_path=b_path,
            output_path=target,
            threshold_match_weight=threshold_match_weight,
            retain_matching_columns=False,
            retain_intermediate_calculation_columns=False,
            overwrite=True,
        )
        if ctx is not None:
            nr = pq.read_metadata(target).num_rows
            dur = int((time.perf_counter() - t0) * 1000)
            _report_stage_progress(ctx, idx, total_chunks, 500, 900, rows_out=nr)
            ctx.record_checkpoint("score_chunk", target.name, str(target), nr, dur)
            ctx.record_checkpoint("score", ckey, str(target), nr, dur)
        scored.append(target)
    return scored
