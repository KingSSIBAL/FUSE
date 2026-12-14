"""Coverage-guided per-line test selection and content-hash caching for Cosmic Ray (PR 3.1a)."""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import sqlite3
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import closing, suppress
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from cosmic_ray.work_item import WorkItem

_MAX_NODE_CMD_CHARS = 4000
_MIN_TIMEOUT_SECONDS = 15.0
_GLOBAL_TIMEOUT_CAP_SECONDS = 300.0
_PHASE_SUFFIXES = frozenset({"setup", "run", "teardown"})
_SIMPLE_MULTILINE_NODES = (
    ast.Assign,
    ast.AnnAssign,
    ast.AugAssign,
    ast.Return,
    ast.Expr,
    ast.Raise,
    ast.Assert,
    ast.Delete,
)
_UNCOVERED_MSG = "uncovered line (pre-pass --cov-context=test)"
_FAILED_NODE_RE = re.compile(r"^FAILED\s+(.+?)(?:\s+-\s+.*)?$", re.MULTILINE)


def mutant_history_key(rel_module_path: str, operator_name: str, occurrence: int) -> str:
    """Build a stable cross-run key identifying a single mutant for kill-history ordering."""
    norm = PurePosixPath(rel_module_path.replace("\\", "/")).as_posix().lstrip("./")
    return f"{norm}|{operator_name}|{int(occurrence)}"


def load_kill_history(path: Path | None) -> dict[str, str]:
    """Load mutant_key -> killing_test JSON mapping, recovering cleanly from missing or corrupt files."""
    if path is None or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str) and k and v}


def _replace_kill_history_best_effort(tmp_path: Path, dest: Path) -> None:
    for attempt in range(3):
        try:
            tmp_path.replace(dest)
            return
        except OSError:
            if attempt < 2:
                time.sleep(0.02 * (attempt + 1))
    with suppress(OSError):
        tmp_path.unlink(missing_ok=True)


def save_kill_history(path: Path | None, updates: Mapping[str, str]) -> None:
    """Merge new killing-test entries into kill-history JSON on disk atomically via temp file + os.replace."""
    clean_updates = {str(k): str(v) for k, v in updates.items() if k and v}
    if path is None or not clean_updates:
        return
    merged = load_kill_history(path)
    merged.update(clean_updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".kill-hist-", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(merged, handle, sort_keys=True, indent=2)
            handle.write("\n")
        _replace_kill_history_best_effort(tmp_path, path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _canon_engine_rel(raw_path: str, engine_root: Path) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(engine_root.resolve()).as_posix()
        except ValueError:
            pass
    norm = PurePosixPath(raw_path.replace("\\", "/")).as_posix().lstrip("./")
    if norm.startswith("engine/"):
        return norm[len("engine/") :]
    idx = norm.find("src/fused_engine/")
    return norm[idx:] if idx >= 0 else norm


def _strip_context_phase(ctx: str) -> str:
    base, sep, phase = ctx.rpartition("|")
    return base if sep and phase in _PHASE_SUFFIXES else ctx


def _hash_path_tree(hasher: Any, path: Path, base: Path) -> None:
    if path.is_file():
        rel = (
            path.resolve().relative_to(base.resolve()).as_posix()
            if path.resolve().is_relative_to(base.resolve())
            else path.name
        )
        hasher.update(rel.encode("utf-8") + b"\x00")
        hasher.update(path.read_bytes() + b"\x00")
        return
    if path.is_dir():
        for child in sorted(path.rglob("*.py")):
            _hash_path_tree(hasher, child, base)


def compute_module_cache_key(
    repo_root: Path, mod_path: str, test_paths: Sequence[str], *, diff_file: Path | None = None, shard: str = ""
) -> str:
    """Compute a deterministic SHA-256 cache key for a module's source, tests, lockfile, and mutation helpers."""
    h = hashlib.sha256()
    engine_root = repo_root / "engine"
    _hash_path_tree(h, engine_root / mod_path, repo_root)
    for test_rel in sorted(set(test_paths)):
        _hash_path_tree(h, engine_root / test_rel, repo_root)
    for extra in (
        engine_root / "uv.lock",
        engine_root / "tests/conftest.py",
        repo_root / "tools/cr_filter_annotations.py",
        repo_root / "tools/cr_cov_select.py",
        repo_root / "tools/run_mutation_fork.py",
        repo_root / "tools/cr_schemata.py",
    ):
        if extra.is_file():
            _hash_path_tree(h, extra, repo_root)
    h.update(f"shard={shard}\x00".encode())
    if diff_file is not None and diff_file.is_file():
        h.update(b"diff=\x00" + diff_file.read_bytes() + b"\x00")
    return h.hexdigest()


def load_coverage_contexts(cov_path: Path, engine_root: Path) -> dict[str, dict[int, set[str]]]:
    """Read per-line test contexts from a coverage.py SQLite data file."""
    import coverage

    out: dict[str, dict[int, set[str]]] = {}
    with closing(coverage.CoverageData(basename=str(cov_path))) as cov_data:
        cov_data.read()
        for fname in cov_data.measured_files():
            rel = _canon_engine_rel(fname, engine_root)
            line_map = out.setdefault(rel, {})
            for lineno, contexts in cov_data.contexts_by_lineno(fname).items():
                line_map.setdefault(int(lineno), set()).update(contexts)
    return out


def _parse_junit_testcases(junit_path: Path | None) -> list[tuple[str, str, float]]:
    if junit_path is None or not junit_path.is_file():
        return []
    try:
        tree = ET.parse(junit_path)  # noqa: S314
    except (ET.ParseError, OSError):
        return []
    parsed: list[tuple[str, str, float]] = []
    for tc in tree.iter("testcase"):
        name = tc.attrib.get("name", "")
        raw_time = tc.attrib.get("time")
        if not name or not raw_time:
            continue
        try:
            elapsed = float(raw_time)
        except ValueError:
            continue
        if math.isfinite(elapsed) and elapsed >= 0.0:
            parsed.append((tc.attrib.get("classname", ""), name, elapsed))
    return parsed


def load_junit_durations(junit_path: Path | None) -> dict[str, float]:
    """Parse per-test wall-clock durations from a pytest JUnit XML report."""
    durations: dict[str, float] = {}
    for classname, name, elapsed in _parse_junit_testcases(junit_path):
        durations[f"{classname}::{name}"] = elapsed
        durations.setdefault(name, elapsed)
    return durations


def load_junit_testcase_times(junit_path: Path | None) -> list[float]:
    """Parse exact per-testcase serial durations (seconds) from a pytest JUnit XML report."""
    return [elapsed for _, _, elapsed in _parse_junit_testcases(junit_path)]


def compute_global_timeout(testcase_times: Sequence[float], *, fallback_timeout: float) -> float:
    """Compute JUnit-derived full-suite timeout capped at 300s unless a single test needs more."""
    valid = [float(t) for t in testcase_times if math.isfinite(t) and t >= 0.0]
    if not valid:
        return round(max(_MIN_TIMEOUT_SECONDS, float(fallback_timeout)), 1)
    serial_sum = sum(valid)
    max_single = max(valid)
    cap = max(_GLOBAL_TIMEOUT_CAP_SECONDS, 5.0 * max_single + 15.0)
    return round(max(_MIN_TIMEOUT_SECONDS, min(cap, 5.0 * serial_sum + 15.0)), 1)


def _lookup_node_duration(node_id: str, durations: Mapping[str, float]) -> float | None:
    file_part, sep, rest = node_id.partition("::")
    if not sep:
        return None
    mod_cls = file_part.removesuffix(".py").replace("/", ".")
    prefix, bracket, param = rest.partition("[")
    parts = prefix.split("::")
    test_name = f"{parts[-1]}{bracket}{param}"
    full_cls = f"{mod_cls}.{'.'.join(parts[:-1])}" if len(parts) > 1 else mod_cls
    if (d := durations.get(f"{full_cls}::{test_name}")) is not None:
        return d
    return durations.get(test_name)


def _duration_for_node(node_id: str, durations: Mapping[str, float]) -> float:
    dur = _lookup_node_duration(node_id, durations)
    return dur if dur is not None else 0.0


def compute_item_timeout(
    selected: Sequence[str] | None,
    durations: Mapping[str, float],
    *,
    global_timeout: float,
    resolved_targets: Sequence[str] | None = None,
) -> float:
    """Compute per-mutant timeout: targeted JUnit sum with 5x+15s headroom, or global_timeout on fallback."""
    g_to = max(_MIN_TIMEOUT_SECONDS, float(global_timeout))
    if not selected or not durations:
        return round(g_to, 1)
    if resolved_targets is not None and any("::" not in t for t in resolved_targets):
        return round(g_to, 1)
    matched = [_lookup_node_duration(nid, durations) for nid in selected]
    if any(d is None or not math.isfinite(d) or d < 0.0 for d in matched):
        return round(g_to, 1)
    total_dur = sum(d for d in matched if d is not None)
    return round(max(_MIN_TIMEOUT_SECONDS, min(g_to, 5.0 * total_dur + 15.0)), 1)


def _record_span(spans: dict[int, tuple[int, int]], start: int, end: int) -> None:
    if end <= start:
        return
    for ln in range(start, end + 1):
        prev = spans.get(ln)
        if prev is None or (end - start) < (prev[1] - prev[0]):
            spans[ln] = (start, end)


def _header_span(node: ast.AST) -> tuple[int, int] | None:
    body = getattr(node, "body", None)
    ln = getattr(node, "lineno", None)
    if not body or ln is None:
        return None
    first_body = getattr(body[0], "lineno", None)
    if first_body is None or first_body - 1 <= ln:
        return None
    return (ln, first_body - 1)


def _target_span(node: ast.AST) -> tuple[int, int] | None:
    if isinstance(
        node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.With, ast.AsyncWith, ast.ExceptHandler)
    ):
        return _header_span(node)
    target: ast.AST | None = None
    if isinstance(node, _SIMPLE_MULTILINE_NODES):
        target = node
    elif isinstance(node, (ast.If, ast.While)):
        target = node.test
    elif isinstance(node, (ast.For, ast.AsyncFor)):
        target = node.iter
    if target is None:
        return None
    ln, eln = getattr(target, "lineno", None), getattr(target, "end_lineno", None)
    return (ln, eln) if ln is not None and eln is not None and eln > ln else None


def build_simple_stmt_spans(source_path: Path) -> dict[int, tuple[int, int]]:
    """Map lines inside multi-line simple statements, decorators, or compound headers to their enclosing span."""
    if not source_path.is_file():
        return {}
    raw = source_path.read_bytes().removeprefix(b"\xef\xbb\xbf")
    tree = ast.parse(raw, filename=str(source_path))
    spans: dict[int, tuple[int, int]] = {}
    for node in ast.walk(tree):
        if (span := _target_span(node)) is not None:
            _record_span(spans, span[0], span[1])
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                d_end = getattr(dec, "end_lineno", None)
                if d_end is not None and d_end > dec.lineno:
                    _record_span(spans, dec.lineno, d_end)
    return spans


def _add_line_range(out: set[int], start: int, end: int | None) -> None:
    out.update(range(start, max(start, start if end is None else end) + 1))


def _add_decorator_and_header_lines(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, out: set[int]) -> None:
    for dec in node.decorator_list:
        _add_line_range(out, dec.lineno, getattr(dec, "end_lineno", None))
    first_body = getattr(node.body[0], "lineno", node.lineno) if node.body else node.lineno
    _add_line_range(out, node.lineno, max(node.lineno, first_body - 1))


def _collect_compound_import_lines(stmt: ast.stmt, out: set[int]) -> bool:
    if isinstance(stmt, ast.Match):
        _add_line_range(out, stmt.lineno, getattr(stmt.subject, "end_lineno", stmt.lineno))
        for case in stmt.cases:
            _add_line_range(out, case.pattern.lineno, getattr(case.guard or case.pattern, "end_lineno", None))
            _collect_import_lines(case.body, out)
        return True
    if not isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.TryStar)):
        return False
    first_body = getattr(stmt.body[0], "lineno", stmt.lineno) if stmt.body else stmt.lineno
    _add_line_range(out, stmt.lineno, max(stmt.lineno, first_body - 1))
    _collect_import_lines(stmt.body, out)
    for attr in ("orelse", "finalbody"):
        if branch := getattr(stmt, attr, None):
            _collect_import_lines(branch, out)
    for handler in getattr(stmt, "handlers", ()):
        h_body = getattr(handler.body[0], "lineno", handler.lineno) if handler.body else handler.lineno
        _add_line_range(out, handler.lineno, max(handler.lineno, h_body - 1))
        _collect_import_lines(handler.body, out)
    return True


def _collect_import_lines(stmts: Sequence[ast.stmt], out: set[int]) -> None:
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _add_decorator_and_header_lines(stmt, out)
        elif isinstance(stmt, ast.ClassDef):
            _add_decorator_and_header_lines(stmt, out)
            _collect_import_lines(stmt.body, out)
        elif not _collect_compound_import_lines(stmt, out):
            _add_line_range(out, stmt.lineno, getattr(stmt, "end_lineno", None))


def build_import_time_lines(source_path: Path) -> set[int]:
    """Return 1-based line numbers executed once at module import or class definition time."""
    if not source_path.is_file():
        return set()
    raw = source_path.read_bytes().removeprefix(b"\xef\xbb\xbf")
    tree = ast.parse(raw, filename=str(source_path))
    lines: set[int] = set()
    _collect_import_lines(tree.body, lines)
    return lines


def _collect_range_contexts(line_map: Mapping[int, set[str]], start: int, end: int) -> set[str]:
    found: set[str] = set()
    for ln in range(start, max(start, end) + 1):
        if (ctxs := line_map.get(ln)) is not None:
            found.update(ctxs)
    return found


def _contexts_for_spec(
    rel_path: str,
    start_row: int,
    end_row: int,
    cov_map: Mapping[str, Mapping[int, set[str]]],
    *,
    engine_root: Path,
    stmt_cache: dict[str, dict[int, tuple[int, int]]],
) -> set[str]:
    if not (line_map := cov_map.get(rel_path)):
        return set()
    if found := _collect_range_contexts(line_map, start_row, end_row):
        return found
    if rel_path not in stmt_cache:
        stmt_cache[rel_path] = build_simple_stmt_spans(engine_root / rel_path)
    if (span := stmt_cache[rel_path].get(start_row)) is not None:
        return _collect_range_contexts(line_map, span[0], span[1])
    return set()


def _overlaps_import_lines(
    rel_path: str, start_row: int, end_row: int, *, engine_root: Path, import_cache: dict[str, set[int]]
) -> bool:
    if rel_path not in import_cache:
        import_cache[rel_path] = build_import_time_lines(engine_root / rel_path)
    imp_lines = import_cache[rel_path]
    return any(ln in imp_lines for ln in range(start_row, max(start_row, end_row) + 1))


def _promote_killing_test(nodes: list[str], prev_killer: str | None) -> list[str]:
    if not prev_killer or prev_killer not in nodes:
        return nodes
    return [prev_killer, *(n for n in nodes if n != prev_killer)]


def select_tests_for_work_item(
    specs: Sequence[tuple[str, int, int]],
    cov_map: Mapping[str, Mapping[int, set[str]]],
    durations: Mapping[str, float],
    *,
    engine_root: Path,
    stmt_cache: dict[str, dict[int, tuple[int, int]]],
    import_cache: dict[str, set[int]] | None = None,
    kill_history: Mapping[str, str] | None = None,
    history_key: str | None = None,
) -> list[str] | None:
    """Return [] if uncovered, None if import-time/setup fallback needed, or fastest-first node IDs."""
    imp_cache = import_cache if import_cache is not None else {}
    contexts: set[str] = set()
    import_time = False
    for mod_path, start_row, end_row in specs:
        rel = _canon_engine_rel(mod_path, engine_root)
        spec_ctxs = _contexts_for_spec(rel, start_row, end_row, cov_map, engine_root=engine_root, stmt_cache=stmt_cache)
        contexts.update(spec_ctxs)
        if spec_ctxs and _overlaps_import_lines(
            rel, start_row, end_row, engine_root=engine_root, import_cache=imp_cache
        ):
            import_time = True
    if not contexts:
        return []
    if "" in contexts or import_time or any(c.endswith("|setup") for c in contexts):
        return None
    ordered = sorted(
        {_strip_context_phase(c) for c in contexts if c}, key=lambda nid: (_duration_for_node(nid, durations), nid)
    )
    prev_killer = kill_history.get(history_key) if (kill_history and history_key) else None
    return _promote_killing_test(ordered, prev_killer)


def mark_uncovered_survived(
    db_path: Path,
    cov_map: Mapping[str, Mapping[int, set[str]]],
    *,
    engine_root: Path,
    durations: Mapping[str, float] | None = None,
    kill_history: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, list[str] | None]]:
    """Record uncovered pending mutants as SURVIVED in Cosmic Ray DB; return (uncovered_count, plan)."""
    dur_map = durations or {}
    stmt_cache: dict[str, dict[int, tuple[int, int]]] = {}
    import_cache: dict[str, set[int]] = {}
    with closing(sqlite3.connect(db_path)) as con:
        rows = con.execute(
            "SELECT m.job_id, m.module_path, m.start_pos_row, m.end_pos_row, m.operator_name, m.occurrence "
            "FROM mutation_specs m "
            "JOIN work_items w ON w.job_id = m.job_id "
            "LEFT JOIN work_results r ON r.job_id = w.job_id "
            "WHERE r.job_id IS NULL"
        ).fetchall()
        by_job: dict[str, list[tuple[str, int, int, str, int]]] = {}
        for jid, mp, sr, er, op_name, occ in rows:
            by_job.setdefault(str(jid), []).append((str(mp), int(sr), int(er), str(op_name), int(occ)))
        uncovered_rows: list[tuple[str, str, str, str, str]] = []
        plan: dict[str, list[str] | None] = {}
        for jid, raw_specs in by_job.items():
            specs = [(mp, sr, er) for mp, sr, er, _, _ in raw_specs]
            hkey = (
                mutant_history_key(_canon_engine_rel(raw_specs[0][0], engine_root), raw_specs[0][3], raw_specs[0][4])
                if len(raw_specs) == 1
                else None
            )
            selected = select_tests_for_work_item(
                specs,
                cov_map,
                dur_map,
                engine_root=engine_root,
                stmt_cache=stmt_cache,
                import_cache=import_cache,
                kill_history=kill_history,
                history_key=hkey,
            )
            if selected == []:
                uncovered_rows.append((jid, "NORMAL", _UNCOVERED_MSG, "SURVIVED", ""))
            else:
                plan[jid] = selected
        if uncovered_rows:
            con.executemany(
                "INSERT OR REPLACE INTO work_results (job_id, worker_outcome, output, test_outcome, diff) "
                "VALUES (?, ?, ?, ?, ?)",
                uncovered_rows,
            )
            con.commit()
    return len(uncovered_rows), plan


def _format_target(node_or_file: str, engine_root: Path, *, use_abs: bool) -> str:
    if not use_abs:
        return node_or_file
    file_part, sep, rest = node_or_file.partition("::")
    abs_file = (engine_root / file_part).resolve().as_posix()
    return f"{abs_file}::{rest}" if sep else abs_file


def _killer_matches_fallback(
    killer: str, fallback_tests: Sequence[str], known_tests: AbstractSet[str] | None, engine_root: Path
) -> bool:
    if not known_tests or killer not in known_tests:
        return False
    file_part = killer.replace("\\", "/").partition("::")[0].lstrip("./")
    if not file_part or not (engine_root / file_part).is_file():
        return False
    for raw_fb in fallback_tests:
        fb = raw_fb.replace("\\", "/").rstrip("/").lstrip("./")
        if file_part == fb or file_part.startswith(f"{fb}/"):
            return True
    return False


def _resolve_targets(
    selected: list[str] | None,
    fallback_tests: Sequence[str],
    engine_root: Path,
    *,
    use_abs: bool,
    fallback_killer: str | None = None,
    known_tests: AbstractSet[str] | None = None,
) -> tuple[list[str], bool]:
    if not selected:
        base = list(fallback_tests)
        if fallback_killer and _killer_matches_fallback(fallback_killer, fallback_tests, known_tests, engine_root):
            base = list(dict.fromkeys([fallback_killer, *base]))
        return ([_format_target(t, engine_root, use_abs=use_abs) for t in base], False)
    formatted = [_format_target(n, engine_root, use_abs=use_abs) for n in selected]
    if sum(len(x) + 3 for x in formatted) <= _MAX_NODE_CMD_CHARS:
        return (formatted, True)
    unique_files = list(dict.fromkeys(n.partition("::")[0] for n in selected))
    return ([_format_target(f, engine_root, use_abs=use_abs) for f in unique_files], True)


def _load_pending_history_keys(db_path: Path, engine_root: Path) -> dict[str, str]:
    if not db_path.is_file():
        return {}
    with closing(sqlite3.connect(db_path)) as con:
        rows = con.execute(
            "SELECT m.job_id, m.module_path, m.operator_name, m.occurrence "
            "FROM mutation_specs m "
            "JOIN work_items w ON w.job_id = m.job_id "
            "LEFT JOIN work_results r ON r.job_id = w.job_id "
            "WHERE r.job_id IS NULL"
        ).fetchall()
    by_job: dict[str, list[tuple[str, str, int]]] = {}
    for jid, mp, op_name, occ in rows:
        by_job.setdefault(str(jid), []).append((str(mp), str(op_name), int(occ)))
    return {
        jid: mutant_history_key(_canon_engine_rel(specs[0][0], engine_root), specs[0][1], specs[0][2])
        for jid, specs in by_job.items()
        if len(specs) == 1
    }


def _add_junit_known_tests(known: set[str], durations: Mapping[str, float], engine_root: Path) -> None:
    for key in durations:
        if "::" not in key:
            continue
        mod_cls, _, name = key.partition("::")
        parts = mod_cls.split(".")
        for cut in range(len(parts), 0, -1):
            file_rel = "/".join(parts[:cut]) + ".py"
            if not (engine_root / file_rel).is_file():
                continue
            cls_tail = parts[cut:]
            known.add("::".join([file_rel, *cls_tail, name]))


def _collect_known_tests(
    cov_map: Mapping[str, Mapping[int, set[str]]], durations: Mapping[str, float], engine_root: Path
) -> set[str] | None:
    known = {
        _strip_context_phase(ctx) for line_map in cov_map.values() for ctxs in line_map.values() for ctx in ctxs if ctx
    }
    _add_junit_known_tests(known, durations, engine_root)
    return known or None


def _extract_killing_test_from_output(output: str | None) -> str | None:
    if not output:
        return None
    match = _FAILED_NODE_RE.search(output)
    return match.group(1).strip() if match is not None else None


def _build_fallback_killers(
    plan: Mapping[str, list[str] | None],
    job_keys: Mapping[str, str],
    kill_history: Mapping[str, str] | None,
    fallback_tests: Sequence[str],
    known_tests: AbstractSet[str] | None,
    engine_root: Path,
) -> dict[str, str]:
    if not kill_history:
        return {}
    out: dict[str, str] = {}
    for jid, hkey in job_keys.items():
        if (
            plan.get(jid) is None
            and (killer := kill_history.get(hkey))
            and _killer_matches_fallback(killer, fallback_tests, known_tests, engine_root)
        ):
            out[jid] = killer
    return out


def _persist_job_kills(
    kill_history_path: Path | None, job_keys: Mapping[str, str], job_kills: Mapping[str, str]
) -> None:
    if kill_history_path is None or not job_kills:
        return
    updates = {job_keys[jid]: killer for jid, killer in job_kills.items() if jid in job_keys and killer}
    save_kill_history(kill_history_path, updates)


def build_pytest_command(python_exe: str, targets: Sequence[str], *, http_worker_mode: bool) -> str:
    """Build a POSIX-shlex-quoted pytest command for Cosmic Ray execution."""
    parts = [python_exe.replace("\\", "/"), "-m", "pytest"]
    if http_worker_mode:
        parts.extend(["-c", "pyproject.toml", "--rootdir=."])
    parts.extend(["-o", "addopts=", "--import-mode=importlib", "-p", "no:cov", "-p", "no:cacheprovider"])
    parts.extend(["-x", "-q", "--tb=no"])
    parts.extend(targets)
    return " ".join(shlex.quote(p) for p in parts)


async def _dispatch_http(
    pending: Sequence[WorkItem],
    commands: Mapping[str, str],
    worker_urls: Sequence[str],
    timeout: float,
    on_complete: Any,
    *,
    item_timeouts: Mapping[str, float] | None = None,
) -> None:
    from cosmic_ray.distribution.http import send_request
    from cosmic_ray.work_item import WorkerOutcome, WorkResult

    urls = list(worker_urls)
    fetchers: dict[asyncio.Task[Any], tuple[str, str]] = {}

    async def _finish(task: asyncio.Task[Any]) -> None:
        url, job_id = fetchers.pop(task)
        try:
            res = await task
        except Exception as exc:
            res = WorkResult(worker_outcome=WorkerOutcome.ABNORMAL, output=str(exc))
        finally:
            urls.append(url)
        on_complete(job_id, res)

    for item in pending:
        while not urls:
            done, _ = await asyncio.wait(fetchers.keys(), return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                await _finish(t)
        url = urls.pop()
        item_to = item_timeouts.get(item.job_id, timeout) if item_timeouts else timeout
        task = asyncio.create_task(send_request(url, item, commands[item.job_id], item_to))
        fetchers[task] = (url, item.job_id)

    if fetchers:
        done, _ = await asyncio.wait(fetchers.keys(), return_when=asyncio.ALL_COMPLETED)
        for t in done:
            await _finish(t)


_VALID_EXECUTORS = frozenset({"auto", "fork", "http", "local"})


def resolve_executor(executor: str, worker_urls: Sequence[str]) -> str:
    """Resolve effective mutation executor ('fork', 'http', or 'local') for the current platform."""
    if executor not in _VALID_EXECUTORS:
        raise ValueError(f"Unsupported executor {executor!r}; expected one of {sorted(_VALID_EXECUTORS)}")
    has_fork = hasattr(os, "fork")
    if executor == "auto":
        if has_fork and not worker_urls:
            return "fork"
        return "http" if worker_urls else "local"
    if executor == "fork" and not has_fork:
        raise RuntimeError("Executor 'fork' requires POSIX os.fork()")
    if executor == "http" and not worker_urls:
        raise RuntimeError("Executor 'http' requires at least one --worker-url")
    return executor


def _load_fork_executor() -> Any:
    mod_name = "fuse_run_mutation_fork"
    if (existing := sys.modules.get(mod_name)) is not None:
        return existing
    fork_path = Path(__file__).resolve().with_name("run_mutation_fork.py")
    spec = importlib.util.spec_from_file_location(mod_name, fork_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load fork executor from {fork_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _resolve_fork_targets(
    selected: list[str] | None, fallback_tests: Sequence[str], engine_root: Path
) -> tuple[list[str], bool]:
    return _resolve_targets(selected, fallback_tests, engine_root, use_abs=False)


def _build_plan_item_timeouts(
    plan: Mapping[str, list[str] | None],
    durations: Mapping[str, float] | None,
    *,
    fallback_tests: Sequence[str],
    engine_root: Path,
    global_timeout: float,
    use_abs: bool,
) -> dict[str, float]:
    if not durations:
        return {}
    out: dict[str, float] = {}
    for jid, selected in plan.items():
        if not selected:
            continue
        resolved, is_targeted = _resolve_targets(selected, fallback_tests, engine_root, use_abs=use_abs)
        if is_targeted:
            out[jid] = compute_item_timeout(
                selected, durations, global_timeout=global_timeout, resolved_targets=resolved
            )
    return out


def _execute_fork_mode(
    db_path: Path,
    plan: Mapping[str, list[str] | None],
    *,
    fallback_tests: Sequence[str],
    engine_root: Path,
    timeout: float,
    workers: int,
    job_keys: Mapping[str, str],
    fallback_killers: Mapping[str, str],
    kill_history_path: Path | None,
    item_timeouts: Mapping[str, float] | None = None,
) -> tuple[int, int]:
    fork_mod = _load_fork_executor()
    job_kills: dict[str, str] = {}
    kwargs: dict[str, Any] = {
        "fallback_tests": fallback_tests,
        "engine_root": engine_root,
        "timeout": timeout,
        "workers": workers,
        "resolve_targets_fn": _resolve_fork_targets,
    }
    if kill_history_path is not None:
        kwargs["killing_tests_out"] = job_kills
    if fallback_killers:
        kwargs["fallback_killers"] = fallback_killers
    if item_timeouts:
        kwargs["item_timeouts"] = item_timeouts
    counts = tuple(fork_mod.execute_fork_plan(db_path, plan, **kwargs))
    _persist_job_kills(kill_history_path, job_keys, job_kills)
    return (int(counts[0]), int(counts[1]))


def _execute_local_or_http_mode(
    db_path: Path,
    plan: Mapping[str, list[str] | None],
    *,
    python_exe: str,
    fallback_tests: Sequence[str],
    engine_root: Path,
    timeout: float,
    worker_urls: Sequence[str],
    http_mode: bool,
    fallback_killers: Mapping[str, str],
    known_tests: AbstractSet[str] | None,
    job_kills: dict[str, str],
    item_timeouts: Mapping[str, float] | None = None,
) -> tuple[int, int]:
    from cosmic_ray.mutating import mutate_and_test
    from cosmic_ray.work_db import WorkDB, use_db

    targeted_cnt = 0
    fallback_cnt = 0

    def _record_result(work_db: Any, job_id: str, res: Any) -> None:
        work_db.set_result(job_id, res)
        if getattr(res, "is_killed", False) and (
            killer := _extract_killing_test_from_output(getattr(res, "output", None))
        ):
            job_kills[job_id] = killer

    with use_db(db_path, WorkDB.Mode.open) as work_db:
        pending = list(work_db.pending_work_items)
        if not pending:
            return (0, 0)
        commands: dict[str, str] = {}
        for item in pending:
            targets, is_targeted = _resolve_targets(
                plan.get(item.job_id),
                fallback_tests,
                engine_root,
                use_abs=http_mode,
                fallback_killer=fallback_killers.get(item.job_id),
                known_tests=known_tests,
            )
            if is_targeted:
                targeted_cnt += 1
            else:
                fallback_cnt += 1
            commands[item.job_id] = build_pytest_command(python_exe, targets, http_worker_mode=http_mode)
        if http_mode:
            asyncio.run(
                _dispatch_http(
                    pending,
                    commands,
                    worker_urls,
                    timeout,
                    lambda jid, res: _record_result(work_db, jid, res),
                    item_timeouts=item_timeouts,
                )
            )
        else:
            for item in pending:
                item_to = item_timeouts.get(item.job_id, timeout) if item_timeouts else timeout
                res = mutate_and_test(item.mutations, commands[item.job_id], item_to)
                _record_result(work_db, item.job_id, res)
    return (targeted_cnt, fallback_cnt)


def execute_plan(
    db_path: Path,
    plan: Mapping[str, list[str] | None],
    *,
    python_exe: str,
    fallback_tests: Sequence[str],
    engine_root: Path,
    timeout: float,
    worker_urls: Sequence[str],
    executor: str = "auto",
    workers: int = 4,
    kill_history: Mapping[str, str] | None = None,
    kill_history_path: Path | None = None,
    known_tests: AbstractSet[str] | None = None,
    durations: Mapping[str, float] | None = None,
) -> tuple[int, int]:
    """Execute covered pending Cosmic Ray work items with per-mutant targeted test commands."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    mode = resolve_executor(executor, worker_urls)
    job_keys = _load_pending_history_keys(db_path, engine_root) if (kill_history or kill_history_path) else {}
    fallback_killers = _build_fallback_killers(plan, job_keys, kill_history, fallback_tests, known_tests, engine_root)
    item_timeouts = _build_plan_item_timeouts(
        plan,
        durations,
        fallback_tests=fallback_tests,
        engine_root=engine_root,
        global_timeout=timeout,
        use_abs=mode == "http",
    )
    if mode == "fork":
        return _execute_fork_mode(
            db_path,
            plan,
            fallback_tests=fallback_tests,
            engine_root=engine_root,
            timeout=timeout,
            workers=workers,
            job_keys=job_keys,
            fallback_killers=fallback_killers,
            kill_history_path=kill_history_path,
            item_timeouts=item_timeouts,
        )
    job_kills: dict[str, str] = {}
    counts = _execute_local_or_http_mode(
        db_path,
        plan,
        python_exe=python_exe,
        fallback_tests=fallback_tests,
        engine_root=engine_root,
        timeout=timeout,
        worker_urls=worker_urls,
        http_mode=mode == "http",
        fallback_killers=fallback_killers,
        known_tests=known_tests,
        job_kills=job_kills,
        item_timeouts=item_timeouts,
    )
    _persist_job_kills(kill_history_path, job_keys, job_kills)
    return counts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Coverage-guided Cosmic Ray test selector and cache hasher.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_hash = sub.add_parser("hash", help="Print SHA-256 content cache key for a module")
    p_hash.add_argument("--repo-root", type=Path, required=True)
    p_hash.add_argument("--module", required=True)
    p_hash.add_argument("--tests", nargs="+", required=True)
    p_hash.add_argument("--diff-file", type=Path, default=None)
    p_hash.add_argument("--shard", default="")

    p_exec = sub.add_parser("execute", help="Mark uncovered mutants SURVIVED and execute covered mutants")
    p_exec.add_argument("--db", type=Path, required=True)
    p_exec.add_argument("--coverage", type=Path, required=True)
    p_exec.add_argument("--junit", type=Path, default=None)
    p_exec.add_argument("--repo-root", type=Path, required=True)
    p_exec.add_argument("--python-exe", required=True)
    p_exec.add_argument("--fallback-tests", nargs="+", required=True)
    p_exec.add_argument("--timeout", type=float, required=True)
    p_exec.add_argument("--worker-url", action="append", default=[])
    p_exec.add_argument("--executor", choices=("auto", "fork", "http", "local"), default="auto")
    p_exec.add_argument("--workers", type=int, default=4)
    p_exec.add_argument("--kill-history", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    repo_root = args.repo_root.resolve()
    if args.cmd == "hash":
        print(compute_module_cache_key(repo_root, args.module, args.tests, diff_file=args.diff_file, shard=args.shard))
        return 0
    engine_root = repo_root / "engine"
    cov_map = load_coverage_contexts(args.coverage, engine_root)
    durations = load_junit_durations(args.junit)
    effective_timeout = compute_global_timeout(load_junit_testcase_times(args.junit), fallback_timeout=args.timeout)
    kill_history = load_kill_history(args.kill_history)
    known_tests = _collect_known_tests(cov_map, durations, engine_root)
    uncovered, plan = mark_uncovered_survived(
        args.db, cov_map, engine_root=engine_root, durations=durations, kill_history=kill_history
    )
    mode = resolve_executor(args.executor, args.worker_url)
    targeted, fallback = execute_plan(
        args.db,
        plan,
        python_exe=args.python_exe,
        fallback_tests=args.fallback_tests,
        engine_root=engine_root,
        timeout=effective_timeout,
        worker_urls=args.worker_url,
        executor=mode,
        workers=args.workers,
        kill_history=kill_history,
        kill_history_path=args.kill_history,
        known_tests=known_tests,
        durations=durations,
    )
    print(
        f"Coverage-guided mutation ({mode}, global_timeout={effective_timeout:.1f}s): "
        f"{uncovered} uncovered->SURVIVED, {targeted} targeted, {fallback} full-fallback"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
