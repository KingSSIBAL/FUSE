"""Filter provably unevaluated PEP-563 annotation and TYPE_CHECKING mutants from a Cosmic Ray DB."""

from __future__ import annotations

import ast
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

type Span = tuple[tuple[int, int], tuple[int, int]]


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING" and isinstance(test.value, ast.Name) and test.value.id == "typing")


def _node_span(lines: list[bytes], node: ast.AST) -> Span | None:
    ln = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    eln = getattr(node, "end_lineno", None)
    ecol = getattr(node, "end_col_offset", None)
    if ln is None or col is None or eln is None or ecol is None:
        return None
    return ((ln, len(lines[ln - 1][:col].decode("utf-8"))), (eln, len(lines[eln - 1][:ecol].decode("utf-8"))))


# ponytail: treats PEP-563 annotations as unevaluated; skip Pydantic FuseBaseModel / FastAPI APIRouter bodies if mutate ever targets api/ or schemas/
def _unevaluated_nodes(tree: ast.Module, *, has_pep563: bool) -> list[ast.AST]:
    nodes: list[ast.AST] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.If) and _is_type_checking(n.test):
            nodes.extend(n.body)
        elif has_pep563:
            ann = n.annotation if isinstance(n, (ast.arg, ast.AnnAssign)) else (n.returns if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) else None)
            if ann is not None:
                nodes.append(ann)
    return nodes


def collect_unevaluated_spans(source_path: Path) -> list[Span]:
    if not source_path.is_file():
        return []
    raw = source_path.read_bytes().removeprefix(b"\xef\xbb\xbf")
    tree = ast.parse(raw, filename=str(source_path))
    lines = raw.splitlines(keepends=True)
    has_pep563 = any(isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names) for n in tree.body)
    return [sp for node in _unevaluated_nodes(tree, has_pep563=has_pep563) if (sp := _node_span(lines, node)) is not None]


def filter_session_db(db_path: Path) -> int:
    spans_cache: dict[str, list[Span]] = {}
    by_job: dict[str, list[tuple[str, Span]]] = {}
    with closing(sqlite3.connect(db_path)) as con:
        con.execute("PRAGMA foreign_keys = ON")
        for jid, mp, sr, sc, er, ec in con.execute("SELECT job_id, module_path, start_pos_row, start_pos_col, end_pos_row, end_pos_col FROM mutation_specs").fetchall():
            by_job.setdefault(jid, []).append((mp, ((sr, sc), (er, ec))))
        drop_ids = [jid for jid, specs in by_job.items() if specs and all(any(a <= s and e <= b for a, b in spans_cache.setdefault(mp, collect_unevaluated_spans(Path(mp)))) for mp, (s, e) in specs)]
        if drop_ids:
            params = [(jid,) for jid in drop_ids]
            con.executemany("DELETE FROM work_results WHERE job_id = ?", params)
            con.executemany("DELETE FROM mutation_specs WHERE job_id = ?", params)
            con.executemany("DELETE FROM work_items WHERE job_id = ?", params)
            con.commit()
    return len(drop_ids)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("Usage: cr_filter_annotations.py <session.sqlite>", file=sys.stderr)
        return 2
    removed = filter_session_db(Path(args[0]))
    print(f"Filtered {removed} unevaluated annotation/TYPE_CHECKING mutants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
