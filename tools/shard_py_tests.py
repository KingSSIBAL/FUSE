"""Deterministic, runtime-weighted test-file sharder for CI pytest parallelization."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

_DESELECTED_MARKERS: frozenset[str] = frozenset({"accuracy", "lowmem", "cold_start", "contract"})
_COLD_START_SHARD_OVERHEAD = 70_000
_NODE_SETUP_OVERHEAD = 120_000
_DESELECTED_FILE_WEIGHT = 500
_SBOM_TEST_REL = "tests/unit/test_generate_sbom.py"


def collect_test_files(engine_root: Path, subdirs: tuple[str, ...] = ("tests/unit", "tests/integration")) -> list[Path]:
    """Return sorted relative paths (POSIX) of all ``test_*.py`` files under ``subdirs``."""
    files: list[Path] = []
    for sub in subdirs:
        base = engine_root / sub
        if not base.is_dir():
            continue
        files.extend(p.relative_to(engine_root) for p in base.rglob("test_*.py") if p.is_file())
    return sorted(set(files), key=lambda p: p.as_posix())


def _has_decorator_marker(node: ast.AST, markers: frozenset[str]) -> bool:
    for dec in getattr(node, "decorator_list", ()):
        for sub in ast.walk(dec):
            if (isinstance(sub, ast.Name) and sub.id in markers) or (
                isinstance(sub, ast.Attribute) and sub.attr in markers
            ):
                return True
    return False


def _has_module_skip_mark(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets):
            for sub in ast.walk(node.value):
                if (isinstance(sub, ast.Name) and sub.id in _DESELECTED_MARKERS) or (
                    isinstance(sub, ast.Attribute) and sub.attr in _DESELECTED_MARKERS
                ):
                    return True
    return False


def _is_test_func(node: ast.AST) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")


def _iter_test_nodes(tree: ast.Module) -> list[tuple[ast.AST, bool]]:
    nodes: list[tuple[ast.AST, bool]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            cls_skipped = _has_decorator_marker(node, _DESELECTED_MARKERS)
            nodes.extend((item, cls_skipped) for item in node.body if _is_test_func(item))
        elif _is_test_func(node):
            nodes.append((node, False))
    return nodes


def _count_test_stats(tree: ast.Module) -> tuple[int, int, int]:
    """Return ``(total_tests, active_tests, hypothesis_tests)`` excluding deselected CI markers."""
    if _has_module_skip_mark(tree):
        return 1, 0, 0
    nodes = _iter_test_nodes(tree)
    active = 0
    hyp = 0
    for node, parent_skipped in nodes:
        if not parent_skipped and not _has_decorator_marker(node, _DESELECTED_MARKERS):
            active += 1
            hyp += int(_has_decorator_marker(node, frozenset({"given"})))
    return len(nodes), active, hyp


def _estimate_file_weight(engine_root: Path, rel_path: Path) -> tuple[int, bool]:
    """Estimate relative CI wall-clock weight for ``rel_path`` and detect ``cold_start`` markers."""
    full_path = engine_root / rel_path
    raw_size = full_path.stat().st_size
    try:
        src = full_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
    except (OSError, UnicodeDecodeError, SyntaxError):
        return raw_size, False

    has_cold = "cold_start" in src
    total, active, hyp = _count_test_stats(tree)
    if total == 0:
        return raw_size, has_cold
    if active == 0:
        return _DESELECTED_FILE_WEIGHT, has_cold

    posix = rel_path.as_posix()
    is_int = posix.startswith("tests/integration/")
    scale = 2.2 if is_int else (0.6 if posix.startswith("tests/unit/api/") else 1.0)
    weight = int(raw_size * (active / total) * scale)
    weight += active * (4_000 if is_int else 1_000) + hyp * 12_000
    for tokens, bonus in (
        (("RuleBasedStateMachine",), 60_000),
        (("monte_carlo",), 50_000),
        (("cosmic_ray", "cosmic-ray"), 100_000),
        (("subprocess",), 30_000),
    ):
        if any(tok in src for tok in tokens):
            weight += bonus
    if posix == _SBOM_TEST_REL:
        weight += _NODE_SETUP_OVERHEAD
    return weight, has_cold


def partition_shards(engine_root: Path, files: list[Path], total_shards: int) -> list[list[str]]:
    """Partition ``files`` into ``total_shards`` weighted, deterministic buckets (LPT)."""
    if total_shards < 1:
        raise ValueError(f"total_shards must be >= 1, got {total_shards}")
    weighted: list[tuple[str, int]] = []
    any_cold = False
    for path in files:
        weight, has_cold = _estimate_file_weight(engine_root, path)
        any_cold = any_cold or has_cold
        weighted.append((path.as_posix(), weight))
    weighted.sort(key=lambda item: (-item[1], item[0]))

    loads = [0] * total_shards
    if any_cold and total_shards > 1:
        loads[0] = _COLD_START_SHARD_OVERHEAD
    buckets: list[list[str]] = [[] for _ in range(total_shards)]
    for rel_posix, weight in weighted:
        target_idx = min(range(total_shards), key=lambda i: (loads[i], i))
        buckets[target_idx].append(rel_posix)
        loads[target_idx] += weight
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
