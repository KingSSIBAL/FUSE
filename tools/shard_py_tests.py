"""Deterministic, size-balanced test-file sharder for CI pytest parallelization."""

from __future__ import annotations

import argparse
from pathlib import Path


def collect_test_files(engine_root: Path, subdirs: tuple[str, ...] = ("tests/unit", "tests/integration")) -> list[Path]:
    """Return sorted relative paths (POSIX) of all ``test_*.py`` files under ``subdirs``."""
    files: list[Path] = []
    for sub in subdirs:
        base = engine_root / sub
        if not base.is_dir():
            continue
        files.extend(p.relative_to(engine_root) for p in base.rglob("test_*.py") if p.is_file())
    return sorted(set(files), key=lambda p: p.as_posix())


def partition_shards(engine_root: Path, files: list[Path], total_shards: int) -> list[list[str]]:
    """Partition ``files`` into ``total_shards`` size-balanced, deterministic buckets (LPT)."""
    if total_shards < 1:
        raise ValueError(f"total_shards must be >= 1, got {total_shards}")
    sized = sorted(
        ((p.as_posix(), (engine_root / p).stat().st_size) for p in files), key=lambda item: (-item[1], item[0])
    )
    loads = [0] * total_shards
    buckets: list[list[str]] = [[] for _ in range(total_shards)]
    for rel_posix, size in sized:
        target_idx = min(range(total_shards), key=lambda i: (loads[i], i))
        buckets[target_idx].append(rel_posix)
        loads[target_idx] += size
    for bucket in buckets:
        bucket.sort()
    return buckets


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint printing space-separated POSIX test paths for a 1-based shard index."""
    parser = argparse.ArgumentParser(description="Select a deterministic pytest file shard.")
    parser.add_argument("--root", type=Path, default=Path("engine"), help="Engine root directory")
    parser.add_argument("--shard", type=int, required=True, help="1-based shard index (1..total)")
    parser.add_argument("--total", type=int, default=4, help="Total number of shards")
    args = parser.parse_args(argv)

    if args.shard < 1 or args.shard > args.total:
        raise SystemExit(f"--shard must be in 1..{args.total}, got {args.shard}")

    files = collect_test_files(args.root)
    buckets = partition_shards(args.root, files, args.total)
    print(" ".join(buckets[args.shard - 1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
