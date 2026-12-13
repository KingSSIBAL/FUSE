"""Filter provably unevaluated PEP-563 annotation, TYPE_CHECKING, non-diff, and non-shard mutants from a Cosmic Ray DB."""

from __future__ import annotations

import argparse
import ast
import re
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

type Span = tuple[tuple[int, int], tuple[int, int]]
type LineRange = tuple[int, int]
type ShardSpec = tuple[int, int]

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_SAFE_GIT_REF_RE = re.compile(
    r"^[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*(?:\.\.\.?[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*)?$"
)
_SHARD_RE = re.compile(r"^([0-9]+)/([0-9]+)$")
_RUNTIME_BASES = frozenset({"BaseModel", "FuseBaseModel", "DeclarativeBase", "Base"})
_FASTAPI_DI_NAMES = frozenset({"Depends", "Header", "Query", "Body", "Security", "Cookie", "Form", "File"})
_LOGGER_METHODS = frozenset({"debug", "info", "warning", "error", "exception"})
_LOGGER_NAMES = frozenset({"logger", "_logger", "log", "_log"})
_SIDE_EFFECT_EXPR_TYPES = (ast.Call, ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr, ast.Lambda)
_CONTROL_FLOW_EXPR_TYPES = (
    ast.IfExp,
    ast.BoolOp,
    ast.Compare,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)
_REPR_SKIP_NODES = (
    ast.FormattedValue,
    ast.Compare,
    ast.Call,
    ast.Subscript,
    ast.Dict,
    ast.Lambda,
    ast.pattern,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
)
_TEST_GUARDED_NODES = (ast.If, ast.IfExp, ast.While, ast.Assert)


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    )


def _node_span(lines: list[bytes], node: ast.AST) -> Span | None:
    ln = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    eln = getattr(node, "end_lineno", None)
    ecol = getattr(node, "end_col_offset", None)
    if ln is None or col is None or eln is None or ecol is None:
        return None
    return ((ln, len(lines[ln - 1][:col].decode("utf-8"))), (eln, len(lines[eln - 1][:ecol].decode("utf-8"))))


def _expr_tail_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else None


def _is_route_decorator(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    return (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id in {"router", "api_router", "app"}
    )


def _is_runtime_model_class(cls: ast.ClassDef, runtime_bases: set[str]) -> bool:
    if any(_expr_tail_name(d) == "dataclass" for d in cls.decorator_list):
        return True
    return any(_expr_tail_name(b) in runtime_bases for b in cls.bases)


def _is_runtime_import_module(mod: str) -> bool:
    parts = mod.split(".")
    return parts[0] in {"pydantic", "sqlalchemy"} or "schemas" in parts


def _collect_runtime_bases(tree: ast.Module) -> set[str]:
    bases: set[str] = set(_RUNTIME_BASES)
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module and _is_runtime_import_module(stmt.module):
            bases.update(a.asname or a.name for a in stmt.names if a.name != "*")
    cls_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    changed = True
    while changed:
        changed = False
        for cls in cls_nodes:
            if cls.name not in bases and _is_runtime_model_class(cls, bases):
                bases.add(cls.name)
                changed = True
    return bases


def _has_fastapi_marker(node: ast.AST) -> bool:
    return any(
        _expr_tail_name(sub) in _FASTAPI_DI_NAMES
        for sub in ast.walk(node)
        if isinstance(sub, (ast.Name, ast.Attribute))
    )


def _record_func_unevaluated(fn: ast.FunctionDef | ast.AsyncFunctionDef, out: list[ast.AST]) -> None:
    if any(_is_route_decorator(d) for d in fn.decorator_list):
        return
    if fn.returns is not None:
        out.append(fn.returns)
    if _has_fastapi_marker(fn.args):
        return
    all_args = (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg)
    for arg in all_args:
        if arg is not None and arg.annotation is not None:
            out.append(arg.annotation)


def _is_logger_receiver(recv: ast.expr) -> bool:
    if isinstance(recv, ast.Name):
        return recv.id in _LOGGER_NAMES
    if isinstance(recv, ast.Attribute):
        return recv.attr in _LOGGER_NAMES
    if isinstance(recv, ast.Call):
        return _expr_tail_name(recv.func) == "getLogger"
    return False


def _is_logger_call(node: ast.Call) -> bool:
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr in _LOGGER_METHODS
        and _is_logger_receiver(node.func.value)
    )


def _has_side_effect_expr(node: ast.AST) -> bool:
    return any(isinstance(sub, _SIDE_EFFECT_EXPR_TYPES) for sub in ast.walk(node))


def _collect_safe_logger_arg(node: ast.AST, out: list[ast.AST]) -> None:
    if isinstance(node, _SIDE_EFFECT_EXPR_TYPES):
        return
    if _has_side_effect_expr(node):
        # Preserve guards/iterators around side-effecting calls so execution count/order cannot mutate.
        if isinstance(node, _CONTROL_FLOW_EXPR_TYPES):
            return
        for child in ast.iter_child_nodes(node):
            _collect_safe_logger_arg(child, out)
        return
    out.append(node)


def _repr_children(node: ast.AST) -> Iterable[ast.AST]:
    skip_child: ast.AST | None = None
    if isinstance(node, _TEST_GUARDED_NODES):
        skip_child = node.test
    elif isinstance(node, ast.match_case):
        skip_child = node.guard
    return (child for child in ast.iter_child_nodes(node) if child is not skip_child)


def _collect_repr_string_literals(node: ast.AST, out: list[ast.AST]) -> None:
    if isinstance(node, _REPR_SKIP_NODES):
        return
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        out.append(node)
        return
    for child in _repr_children(node):
        _collect_repr_string_literals(child, out)


def _handle_function_node(
    node: ast.FunctionDef | ast.AsyncFunctionDef, *, has_pep563: bool, runtime_bases: set[str], out: list[ast.AST]
) -> None:
    if has_pep563:
        _record_func_unevaluated(node, out)
    if isinstance(node, ast.FunctionDef) and node.name == "__repr__":
        for stmt in node.body:
            _collect_repr_string_literals(stmt, out)
    _walk_nodes(node.body, has_pep563=has_pep563, in_runtime_class=False, runtime_bases=runtime_bases, out=out)


def _record_leaf_unevaluated(node: ast.AST, *, has_pep563: bool, in_runtime_class: bool, out: list[ast.AST]) -> None:
    if isinstance(node, ast.AnnAssign) and has_pep563 and not in_runtime_class:
        out.append(node.annotation)
        return
    if isinstance(node, ast.Call) and _is_logger_call(node):
        for arg in node.args:
            _collect_safe_logger_arg(arg, out)


def _walk_nodes(
    nodes: Iterable[ast.AST], *, has_pep563: bool, in_runtime_class: bool, runtime_bases: set[str], out: list[ast.AST]
) -> None:
    for child in nodes:
        _walk_unevaluated(
            child, has_pep563=has_pep563, in_runtime_class=in_runtime_class, runtime_bases=runtime_bases, out=out
        )


def _walk_unevaluated(
    node: ast.AST, *, has_pep563: bool, in_runtime_class: bool, runtime_bases: set[str], out: list[ast.AST]
) -> None:
    if isinstance(node, ast.If) and _is_type_checking(node.test):
        out.extend(node.body)
        _walk_nodes(
            node.orelse, has_pep563=has_pep563, in_runtime_class=in_runtime_class, runtime_bases=runtime_bases, out=out
        )
        return
    if isinstance(node, ast.ClassDef):
        _walk_nodes(
            node.body,
            has_pep563=has_pep563,
            in_runtime_class=_is_runtime_model_class(node, runtime_bases),
            runtime_bases=runtime_bases,
            out=out,
        )
        return
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        _handle_function_node(node, has_pep563=has_pep563, runtime_bases=runtime_bases, out=out)
        return
    _record_leaf_unevaluated(node, has_pep563=has_pep563, in_runtime_class=in_runtime_class, out=out)
    _walk_nodes(
        ast.iter_child_nodes(node),
        has_pep563=has_pep563,
        in_runtime_class=in_runtime_class,
        runtime_bases=runtime_bases,
        out=out,
    )


def _unevaluated_nodes(tree: ast.Module, *, has_pep563: bool) -> list[ast.AST]:
    nodes: list[ast.AST] = []
    runtime_bases = _collect_runtime_bases(tree) if has_pep563 else set()
    _walk_nodes(tree.body, has_pep563=has_pep563, in_runtime_class=False, runtime_bases=runtime_bases, out=nodes)
    return nodes


def collect_unevaluated_spans(source_path: Path) -> list[Span]:
    if not source_path.is_file():
        return []
    raw = source_path.read_bytes().removeprefix(b"\xef\xbb\xbf")
    tree = ast.parse(raw, filename=str(source_path))
    lines = raw.splitlines(keepends=True)
    has_pep563 = any(
        isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    )
    return list(
        dict.fromkeys(
            sp
            for node in _unevaluated_nodes(tree, has_pep563=has_pep563)
            if (sp := _node_span(lines, node)) is not None
        )
    )


def _parse_diff_target(line: str) -> str | None:
    raw = line[4:].split("\t", 1)[0].strip().strip('"')
    if raw == "/dev/null":
        return None
    if raw.startswith(("a/", "b/")):
        raw = raw[2:]
    norm = PurePosixPath(raw).as_posix().lstrip("./")
    return norm or None


def _parse_hunk_new_span(line: str) -> LineRange | None:
    match = _HUNK_RE.match(line)
    if match is None:
        return None
    start = int(match.group(1))
    count = 1 if match.group(2) is None else int(match.group(2))
    if count <= 0 or start <= 0:
        return None
    return (start, start + count - 1)


def _consume_hunk_line(line: str, new_rem: int) -> tuple[bool, int]:
    if new_rem > 0 and line.startswith((" ", "+")):
        return (True, new_rem - 1)
    if new_rem > 0 and line.startswith(("-", "\\")):
        return (True, new_rem)
    return (False, 0)


def parse_unified_diff(diff_text: str) -> dict[str, list[LineRange]]:
    """Parse unified diff hunks into 1-based inclusive changed line ranges per POSIX path."""
    ranges: dict[str, list[LineRange]] = {}
    current_file: str | None = None
    new_rem = 0
    for line in diff_text.splitlines():
        consumed, new_rem = _consume_hunk_line(line, new_rem)
        if consumed:
            continue
        if line.startswith("diff --git "):
            current_file = None
        elif line.startswith("+++ "):
            current_file = _parse_diff_target(line)
        elif current_file is not None and line.startswith("@@ "):
            span = _parse_hunk_new_span(line)
            if span is not None:
                new_rem = span[1] - span[0] + 1
                ranges.setdefault(current_file, []).append(span)
    return ranges


def _repo_relative_posix(module_path: str, repo_root: Path) -> str | None:
    raw = Path(module_path)
    if raw.is_absolute():
        candidate = raw.resolve()
    elif (Path.cwd() / raw).exists():
        candidate = (Path.cwd() / raw).resolve()
    elif (repo_root / raw).exists():
        candidate = (repo_root / raw).resolve()
    else:
        return None
    try:
        return candidate.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return None


def _resolve_diff_ranges(
    module_path: str, diff_ranges: Mapping[str, Sequence[LineRange]], repo_root: Path | None
) -> Sequence[LineRange]:
    if repo_root is not None and (rel := _repo_relative_posix(module_path, repo_root)) is not None:
        return diff_ranges.get(rel, ())
    norm = PurePosixPath(module_path.replace("\\", "/")).as_posix().lstrip("./")
    if norm in diff_ranges:
        return diff_ranges[norm]
    suffix_hits = [ranges for key, ranges in diff_ranges.items() if key.endswith(f"/{norm}")]
    if len(suffix_hits) == 1:
        return suffix_hits[0]
    prefix_hits = [(key, ranges) for key, ranges in diff_ranges.items() if norm.endswith(f"/{key}")]
    if prefix_hits:
        return max(prefix_hits, key=lambda item: len(item[0]))[1]
    return ()


def _resolve_source_path(module_path: str, repo_root: Path | None) -> Path:
    path = Path(module_path)
    if path.is_file() or repo_root is None:
        return path
    candidate = repo_root / path
    return candidate if candidate.is_file() else path


def _should_keep_spec(
    module_path: str,
    span: Span,
    *,
    spans_cache: dict[str, list[Span]],
    diff_ranges: Mapping[str, Sequence[LineRange]] | None,
    ranges_cache: dict[str, Sequence[LineRange]],
    repo_root: Path | None,
) -> bool:
    start, end = span
    if module_path not in spans_cache:
        spans_cache[module_path] = collect_unevaluated_spans(_resolve_source_path(module_path, repo_root))
    uneval = spans_cache[module_path]
    if any(a <= start and end <= b for a, b in uneval):
        return False
    if diff_ranges is None:
        return True
    if module_path not in ranges_cache:
        ranges_cache[module_path] = _resolve_diff_ranges(module_path, diff_ranges, repo_root)
    intervals = ranges_cache[module_path]
    return any(start[0] <= high and end[0] >= low for low, high in intervals)


def parse_shard(raw: str) -> ShardSpec:
    """Parse a 0-based 'K/N' shard specification (0 <= K < N, N >= 1)."""
    match = _SHARD_RE.fullmatch(raw)
    if match is None:
        raise ValueError(f"Invalid shard spec (expected K/N): {raw}")
    idx, total = int(match.group(1)), int(match.group(2))
    if total < 1 or idx >= total:
        raise ValueError(f"Shard out of range (need 0 <= K < N, N >= 1): {raw}")
    return (idx, total)


def _delete_job_ids(con: sqlite3.Connection, job_ids: Sequence[str]) -> None:
    if not job_ids:
        return
    params = [(jid,) for jid in job_ids]
    con.executemany("DELETE FROM work_results WHERE job_id = ?", params)
    con.executemany("DELETE FROM mutation_specs WHERE job_id = ?", params)
    con.executemany("DELETE FROM work_items WHERE job_id = ?", params)


def _collect_filter_drops(
    con: sqlite3.Connection, *, diff_ranges: Mapping[str, Sequence[LineRange]] | None, repo_root: Path | None
) -> list[str]:
    spans_cache: dict[str, list[Span]] = {}
    ranges_cache: dict[str, Sequence[LineRange]] = {}
    by_job: dict[str, list[tuple[str, Span]]] = {}
    for jid, mp, sr, sc, er, ec in con.execute(
        "SELECT job_id, module_path, start_pos_row, start_pos_col, end_pos_row, end_pos_col FROM mutation_specs"
    ).fetchall():
        by_job.setdefault(jid, []).append((mp, ((sr, sc), (er, ec))))
    return [
        jid
        for jid, specs in by_job.items()
        if specs
        and not any(
            _should_keep_spec(
                mp, sp, spans_cache=spans_cache, diff_ranges=diff_ranges, ranges_cache=ranges_cache, repo_root=repo_root
            )
            for mp, sp in specs
        )
    ]


def _shard_drop_ids(con: sqlite3.Connection, shard: ShardSpec) -> list[str]:
    idx, total = shard
    if total < 1 or idx < 0 or idx >= total:
        raise ValueError(f"Shard out of range (need 0 <= K < N, N >= 1): {idx}/{total}")
    if total == 1:
        return []
    rows = con.execute(
        "SELECT w.job_id "
        "FROM work_items w "
        "LEFT JOIN mutation_specs m ON m.job_id = w.job_id "
        "GROUP BY w.job_id "
        "ORDER BY COALESCE(MIN(m.module_path), ''), "
        "COALESCE(MIN(m.start_pos_row), 0), COALESCE(MIN(m.start_pos_col), 0), "
        "COALESCE(MIN(m.end_pos_row), 0), COALESCE(MIN(m.end_pos_col), 0), "
        "COALESCE(MIN(m.operator_name), ''), COALESCE(MIN(m.occurrence), 0), w.job_id"
    ).fetchall()
    return [str(r[0]) for pos, r in enumerate(rows) if pos % total != idx]


def filter_session_stats(
    db_path: Path,
    *,
    diff_ranges: Mapping[str, Sequence[LineRange]] | None = None,
    repo_root: Path | None = None,
    shard: ShardSpec | None = None,
) -> tuple[int, int]:
    """Delete unevaluated annotation/TYPE_CHECKING, non-diff, and non-shard mutants; return (removed, remaining)."""
    if shard is not None and (shard[1] < 1 or not 0 <= shard[0] < shard[1]):
        raise ValueError(f"Shard out of range (need 0 <= K < N, N >= 1): {shard[0]}/{shard[1]}")
    with closing(sqlite3.connect(db_path)) as con:
        con.execute("PRAGMA foreign_keys = ON")
        drop_ids = _collect_filter_drops(con, diff_ranges=diff_ranges, repo_root=repo_root)
        _delete_job_ids(con, drop_ids)
        shard_drops = _shard_drop_ids(con, shard) if shard is not None else []
        _delete_job_ids(con, shard_drops)
        removed = len(drop_ids) + len(shard_drops)
        if removed:
            con.commit()
        remaining = int(con.execute("SELECT COUNT(*) FROM work_items").fetchone()[0])
    return removed, remaining


def filter_session_db(
    db_path: Path,
    *,
    diff_ranges: Mapping[str, Sequence[LineRange]] | None = None,
    repo_root: Path | None = None,
    shard: ShardSpec | None = None,
) -> int:
    """Filter unevaluated, optional non-diff, and optional non-shard mutants from a Cosmic Ray DB and return the removed count."""
    removed, _ = filter_session_stats(db_path, diff_ranges=diff_ranges, repo_root=repo_root, shard=shard)
    return removed


def _detect_git_root(start: Path) -> Path | None:
    if (git_exe := shutil.which("git")) is None:
        return None
    proc = subprocess.run(  # noqa: S603
        [git_exe, "-C", str(start), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return Path(proc.stdout.strip()).resolve()


def _load_diff_from_git(diff_arg: str, repo_root: Path | None) -> str:
    if _SAFE_GIT_REF_RE.fullmatch(diff_arg) is None:
        raise ValueError(f"Invalid diff ref or missing diff file: {diff_arg}")
    if (git_exe := shutil.which("git")) is None:
        raise RuntimeError("git executable not found on PATH")
    git_root = repo_root if repo_root is not None else Path.cwd()
    proc = subprocess.run(  # noqa: S603
        [git_exe, "-C", str(git_root), "diff", "-U0", diff_arg],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git diff failed for ref: {diff_arg}")
    return proc.stdout


def _load_diff_text(diff_arg: str | None, diff_file: Path | None, repo_root: Path | None) -> str | None:
    if diff_file is not None:
        if not diff_file.is_file():
            raise FileNotFoundError(f"Diff file not found: {diff_file}")
        return diff_file.read_text(encoding="utf-8", errors="replace")
    if diff_arg is None:
        return None
    if (direct := Path(diff_arg)).is_file():
        return direct.read_text(encoding="utf-8", errors="replace")
    if repo_root is not None and (repo_root / diff_arg).is_file():
        return (repo_root / diff_arg).read_text(encoding="utf-8", errors="replace")
    return _load_diff_from_git(diff_arg, repo_root)


def _parse_cli_args(argv: list[str] | None) -> argparse.Namespace | int:
    parser = argparse.ArgumentParser(
        description="Filter unevaluated annotation/TYPE_CHECKING, non-diff, and non-shard mutants from a Cosmic Ray DB."
    )
    parser.add_argument("session", type=Path, help="Path to Cosmic Ray session SQLite database")
    diff_group = parser.add_mutually_exclusive_group()
    diff_group.add_argument("--diff", help="Path to unified diff file or git diff ref/range")
    diff_group.add_argument("--diff-file", type=Path, help="Path to unified diff file")
    parser.add_argument(
        "--repo-root", type=Path, default=None, help="Repository root for resolving relative module paths"
    )
    parser.add_argument("--shard", default=None, help="0-based deterministic shard K/N (0 <= K < N, N >= 1)")
    try:
        return parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as exc:
        if exc.code in (None, 0):
            return 0
        return exc.code if isinstance(exc.code, int) else 2


def _format_summary(removed: int, remaining: int, *, has_diff: bool, shard: ShardSpec | None = None) -> str:
    tag = f" [shard {shard[0]}/{shard[1]}]" if shard is not None else ""
    if not has_diff and shard is None:
        return f"Filtered {removed} unevaluated annotation/TYPE_CHECKING mutants"
    if remaining == 0:
        return f"Filtered {removed} mutants (0 remaining; nothing to execute){tag}"
    scope = "unevaluated/non-diff" if has_diff else "unevaluated/non-shard"
    return f"Filtered {removed} {scope} mutants ({remaining} remaining){tag}"


def main(argv: list[str] | None = None) -> int:
    parsed = _parse_cli_args(argv)
    if isinstance(parsed, int):
        return parsed
    session_path: Path = parsed.session
    if not session_path.is_file():
        print(f"Session DB not found: {session_path}", file=sys.stderr)
        return 2
    repo_root = parsed.repo_root.resolve() if parsed.repo_root is not None else _detect_git_root(Path.cwd())
    try:
        shard = parse_shard(parsed.shard) if parsed.shard is not None else None
        diff_text = _load_diff_text(parsed.diff, parsed.diff_file, repo_root)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    diff_ranges = parse_unified_diff(diff_text) if diff_text is not None else None
    removed, remaining = filter_session_stats(session_path, diff_ranges=diff_ranges, repo_root=repo_root, shard=shard)
    print(_format_summary(removed, remaining, has_diff=diff_ranges is not None, shard=shard))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
