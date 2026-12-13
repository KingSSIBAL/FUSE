"""Mutant schemata compiler (_FUSE_ACTIVE_MUTANT_ID) for Cosmic Ray single-file modules."""

from __future__ import annotations

import ast
import copy
import difflib
import importlib
import json
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet
    from pathlib import Path

SCHEMATA_ID_VAR = "_FUSE_ACTIVE_MUTANT_ID"
SCHEMATA_ENV_VAR = "_FUSE_MUTANT_ID"
SCHEMATA_SETTER = "_fuse_set_mutant_id"
_SCHEMATA_OS_ALIAS = "_fuse_os"
_RESERVED_NAMES = frozenset({SCHEMATA_ID_VAR, SCHEMATA_SETTER, _SCHEMATA_OS_ALIAS})
_MAX_MUTANTS_PER_NODE = 64

_DISALLOWED_OPERATORS = frozenset({"core/ExceptionReplacer", "core/RemoveDecorator", "core/ZeroIterationForLoop"})
_DISALLOWED_EXPR_NODES = (ast.Starred, ast.Slice, ast.NamedExpr, ast.Yield, ast.YieldFrom)
_NON_DESCEND_TYPES = (ast.operator, ast.boolop, ast.unaryop, ast.cmpop, ast.expr_context, ast.alias, ast.arg)
_TARGET_FIELD_BLOCKS: tuple[tuple[type[ast.AST], str], ...] = (
    (ast.FormattedValue, "format_spec"),
    (ast.NamedExpr, "target"),
    (ast.AugAssign, "target"),
    (ast.AnnAssign, "target"),
    (ast.For, "target"),
    (ast.AsyncFor, "target"),
    (ast.comprehension, "target"),
    (ast.withitem, "optional_vars"),
    (ast.Assign, "targets"),
    (ast.Delete, "targets"),
    (ast.ExceptHandler, "type"),
)

_HEADER_SRC = f"""\
import os as {_SCHEMATA_OS_ALIAS}
{SCHEMATA_ID_VAR} = int({_SCHEMATA_OS_ALIAS}.environ.get({SCHEMATA_ENV_VAR!r}, "0") or "0")

def {SCHEMATA_SETTER}(mid):
    global {SCHEMATA_ID_VAR}
    {SCHEMATA_ID_VAR} = int(mid)
    {_SCHEMATA_OS_ALIAS}.environ[{SCHEMATA_ENV_VAR!r}] = str({SCHEMATA_ID_VAR})
"""

type Step = tuple[str, int | None]
type PathKey = tuple[Step, ...]
type NodeMutant = tuple[int, str, ast.AST]


class _MutationSpecLike(Protocol):
    @property
    def module_path(self) -> Path: ...

    @property
    def operator_name(self) -> str: ...

    @property
    def occurrence(self) -> int: ...

    @property
    def operator_args(self) -> Mapping[str, Any]: ...


class _WorkItemLike(Protocol):
    @property
    def job_id(self) -> str: ...

    @property
    def mutations(self) -> Sequence[_MutationSpecLike]: ...


@dataclass(frozen=True)
class CompiledSchemata:
    """Single compiled schemata Python module plus per-job mutant IDs, diffs, and fallback job IDs."""

    module_name: str
    abs_path: Path
    is_pkg: bool
    schemata_source: str
    mutant_id_by_job: dict[str, int]
    diffs_by_job: dict[str, str]
    fallback_job_ids: tuple[str, ...]


def _resolve_abs_path(module_path: Path, engine_root: Path) -> Path:
    return module_path.resolve() if module_path.is_absolute() else (engine_root / module_path).resolve()


def _module_identity(abs_path: Path, engine_root: Path) -> tuple[str, bool]:
    resolved = abs_path.resolve()
    src_root = (engine_root / "src").resolve()
    eng_root = engine_root.resolve()
    if resolved.is_relative_to(src_root):
        rel = resolved.relative_to(src_root)
    elif resolved.is_relative_to(eng_root):
        rel = resolved.relative_to(eng_root)
    else:
        raise ValueError(f"Module path {resolved} is outside engine root {eng_root}")
    is_pkg = rel.name == "__init__.py"
    parts = rel.parent.parts if is_pkg else (*rel.parent.parts, rel.stem)
    if not parts:
        raise ValueError(f"Cannot derive dotted module name from {resolved}")
    return (".".join(parts), is_pkg)


def _make_single_diff(orig_src: str, mut_src: str, abs_path: Path, engine_root: Path) -> str:
    eng_root = engine_root.resolve()
    resolved = abs_path.resolve()
    label = resolved.relative_to(eng_root).as_posix() if resolved.is_relative_to(eng_root) else str(resolved)
    lines = ["--- mutation diff ---"]
    lines.extend(
        difflib.unified_diff(
            orig_src.split("\n"), mut_src.split("\n"), fromfile=f"a/{label}", tofile=f"b/{label}", lineterm=""
        )
    )
    return "\n".join(lines)


def _uses_reserved_names(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _RESERVED_NAMES:
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in _RESERVED_NAMES:
            return True
        if isinstance(node, ast.arg) and node.arg in _RESERVED_NAMES:
            return True
        if isinstance(node, ast.alias) and (node.asname or node.name) in _RESERVED_NAMES:
            return True
    return False


def _values_equal(v1: Any, v2: Any) -> bool:
    if isinstance(v1, ast.AST) and isinstance(v2, ast.AST):
        return _ast_equal(v1, v2)
    if isinstance(v1, list) and isinstance(v2, list):
        return len(v1) == len(v2) and all(_values_equal(a, b) for a, b in zip(v1, v2, strict=True))
    return type(v1) is type(v2) and bool(v1 == v2)


def _ast_equal(a: ast.AST, b: ast.AST) -> bool:
    if type(a) is not type(b):
        return False
    return all(_values_equal(getattr(a, field), getattr(b, field)) for field in a._fields)


def _collect_list_field_diffs(
    field: str, v1: list[Any], v2: list[Any], child_diffs: list[tuple[Step, ast.AST, ast.AST]]
) -> bool:
    if len(v1) != len(v2):
        return True
    for idx, (c1, c2) in enumerate(zip(v1, v2, strict=True)):
        if isinstance(c1, ast.AST) and isinstance(c2, ast.AST):
            if not _ast_equal(c1, c2):
                child_diffs.append(((field, idx), c1, c2))
        elif type(c1) is not type(c2) or c1 != c2:
            return True
    return False


def _collect_field_diffs(orig: ast.AST, mut: ast.AST) -> tuple[bool, list[tuple[Step, ast.AST, ast.AST]]]:
    child_diffs: list[tuple[Step, ast.AST, ast.AST]] = []
    for field in orig._fields:
        v1, v2 = getattr(orig, field), getattr(mut, field)
        if isinstance(v1, list) and isinstance(v2, list):
            if _collect_list_field_diffs(field, v1, v2, child_diffs):
                return (True, [])
        elif isinstance(v1, ast.AST) and isinstance(v2, ast.AST):
            if not _ast_equal(v1, v2):
                child_diffs.append(((field, None), v1, v2))
        elif type(v1) is not type(v2) or v1 != v2:
            return (True, [])
    return (False, child_diffs)


def _find_lowest_diff(orig: ast.AST, mut: ast.AST, path: PathKey = ()) -> tuple[PathKey, ast.AST, ast.AST] | None:
    if type(orig) is not type(mut):
        return (path, orig, mut)
    direct_diff, child_diffs = _collect_field_diffs(orig, mut)
    if direct_diff or len(child_diffs) > 1:
        return (path, orig, mut)
    if not child_diffs:
        return None
    step, c1, c2 = child_diffs[0]
    if isinstance(c1, _NON_DESCEND_TYPES) or isinstance(c2, _NON_DESCEND_TYPES):
        return (path, orig, mut)
    return _find_lowest_diff(c1, c2, (*path, step))


def _overlaps_lines(node: ast.AST, forbidden_lines: AbstractSet[int]) -> bool:
    if not forbidden_lines:
        return False
    start = getattr(node, "lineno", None)
    if start is None:
        return True
    end = getattr(node, "end_lineno", start)
    end_ln = start if end is None else max(start, end)
    return any(ln in forbidden_lines for ln in range(start, end_ln + 1))


def _walk_path_ancestors(tree: ast.AST, path: PathKey) -> tuple[bool, ast.AST | None, Step | None]:
    cur: ast.AST = tree
    in_func_body = False
    parent: ast.AST | None = None
    last_step: Step | None = None
    for field, idx in path:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if field != "body":
                return (False, None, None)
            in_func_body = True
        elif isinstance(cur, ast.ClassDef):
            if field != "body":
                return (False, None, None)
            in_func_body = False
        elif isinstance(cur, ast.pattern):
            return (False, None, None)
        parent = cur
        last_step = (field, idx)
        val = getattr(cur, field)
        cur = val[idx] if idx is not None else val
    return (in_func_body, parent, last_step)


def _is_blocked_expr_slot(parent: ast.AST | None, last_step: Step | None) -> bool:
    if parent is None or last_step is None:
        return True
    if isinstance(parent, ast.JoinedStr):
        return True
    field = last_step[0]
    return any(isinstance(parent, cls) and field == blocked_field for cls, blocked_field in _TARGET_FIELD_BLOCKS)


def _classify_diff(
    orig_tree: ast.Module, path: PathKey, orig_node: ast.AST, mut_node: ast.AST, import_time_lines: AbstractSet[int]
) -> str | None:
    if not path or _overlaps_lines(orig_node, import_time_lines):
        return None
    in_func_body, parent, last_step = _walk_path_ancestors(orig_tree, path)
    if not in_func_body or last_step is None:
        return None
    if (
        isinstance(orig_node, (ast.Break, ast.Continue))
        and isinstance(mut_node, (ast.Break, ast.Continue))
        and type(orig_node) is not type(mut_node)
        and last_step[1] is not None
    ):
        return "stmt_swap"
    if not (isinstance(orig_node, ast.expr) and isinstance(mut_node, ast.expr)):
        return None
    if isinstance(orig_node, _DISALLOWED_EXPR_NODES) or isinstance(mut_node, _DISALLOWED_EXPR_NODES):
        return None
    if isinstance(getattr(orig_node, "ctx", None), (ast.Store, ast.Del)) or isinstance(
        getattr(mut_node, "ctx", None), (ast.Store, ast.Del)
    ):
        return None
    return None if _is_blocked_expr_slot(parent, last_step) else "expr"


def _index_parso_positions(parso_tree: Any, operator: Any, needed_occs: AbstractSet[int]) -> dict[int, tuple[Any, int]]:
    base_node_cls: Any = importlib.import_module("parso.tree").BaseNode

    hits: dict[int, tuple[Any, int]] = {}
    count = 0

    def _walk(node: Any) -> None:
        nonlocal count
        for idx, _ in enumerate(operator.mutation_positions(node)):
            if count in needed_occs:
                hits[count] = (node, idx)
            count += 1
        if isinstance(node, base_node_cls):
            for child in node.children:
                _walk(child)

    _walk(parso_tree)
    return hits


def _mutate_parso_node(parso_tree: Any, node: Any, index: int, operator: Any) -> str | None:
    parent = getattr(node, "parent", None)
    if parent is None:
        return None
    c_idx = parent.children.index(node)
    node.parent = None
    try:
        clone = copy.deepcopy(node)
    finally:
        node.parent = parent
    clone.parent = parent
    mut_node = operator.mutate(clone, index)
    if mut_node is None:
        parent.children.pop(c_idx)
        try:
            return str(parso_tree.get_code())
        finally:
            parent.children.insert(c_idx, node)
    parent.children[c_idx] = mut_node
    try:
        return str(parso_tree.get_code())
    finally:
        parent.children[c_idx] = node


def _parso_node_overlaps_import_lines(node: Any, import_time_lines: AbstractSet[int]) -> bool:
    if not import_time_lines:
        return False
    start_pos = getattr(node, "start_pos", None)
    end_pos = getattr(node, "end_pos", None)
    if not start_pos or not end_pos:
        return False
    return any(ln in import_time_lines for ln in range(int(start_pos[0]), max(int(start_pos[0]), int(end_pos[0])) + 1))


def _mutant_id_eq(mid: int) -> ast.Compare:
    return ast.Compare(
        left=ast.Name(id=SCHEMATA_ID_VAR, ctx=ast.Load()), ops=[ast.Eq()], comparators=[ast.Constant(value=mid)]
    )


def _wrap_expr_mutants(base_expr: ast.expr, expr_muts: Sequence[NodeMutant]) -> ast.expr:
    result = base_expr
    for mid, _, mut_node in reversed(expr_muts):
        if isinstance(mut_node, ast.expr):
            result = ast.IfExp(test=_mutant_id_eq(mid), body=copy.deepcopy(mut_node), orelse=result)
    return result


def _wrap_stmt_swaps(orig_stmt: ast.stmt, swaps: Sequence[NodeMutant]) -> ast.stmt:
    result: ast.stmt = orig_stmt
    for mid, _, mut_node in reversed(swaps):
        if isinstance(mut_node, ast.stmt):
            result = ast.If(test=_mutant_id_eq(mid), body=[copy.deepcopy(mut_node)], orelse=[result])
    return result


def _rewrite_list_field(
    items: list[Any], field: str, path: PathKey, mutants_by_path: Mapping[PathKey, list[NodeMutant]]
) -> list[Any]:
    out: list[Any] = []
    for idx, child in enumerate(items):
        if not isinstance(child, ast.AST):
            out.append(child)
            continue
        child_path = (*path, (field, idx))
        swaps = [m for m in mutants_by_path.get(child_path, ()) if m[1] == "stmt_swap"]
        if swaps and isinstance(child, ast.stmt):
            out.append(_wrap_stmt_swaps(child, swaps))
        else:
            out.append(_rewrite_node(child, child_path, mutants_by_path))
    return out


def _rewrite_node(node: ast.AST, path: PathKey, mutants_by_path: Mapping[PathKey, list[NodeMutant]]) -> ast.AST:
    for field in node._fields:
        val = getattr(node, field)
        if isinstance(val, list):
            setattr(node, field, _rewrite_list_field(val, field, path, mutants_by_path))
        elif isinstance(val, ast.AST):
            setattr(node, field, _rewrite_node(val, (*path, (field, None)), mutants_by_path))
    expr_muts = [m for m in mutants_by_path.get(path, ()) if m[1] == "expr"]
    if expr_muts and isinstance(node, ast.expr):
        return _wrap_expr_mutants(node, expr_muts)
    return node


def _header_insert_index(body: Sequence[ast.stmt]) -> int:
    idx = 0
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        idx = 1
    while idx < len(body):
        stmt = body[idx]
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            idx += 1
        else:
            break
    return idx


def _inject_schemata_header(tree: ast.Module) -> None:
    header_stmts = ast.parse(_HEADER_SRC).body
    insert_at = _header_insert_index(tree.body)
    tree.body[insert_at:insert_at] = header_stmts


def _group_eligible_specs(
    items: Sequence[_WorkItemLike], abs_path: Path, engine_root: Path
) -> tuple[dict[tuple[str, str], tuple[dict[str, Any], list[tuple[str, int]]]], list[str]]:
    grouped: dict[tuple[str, str], tuple[dict[str, Any], list[tuple[str, int]]]] = {}
    fallback: list[str] = []
    target_resolved = abs_path.resolve()
    for item in items:
        if len(item.mutations) != 1:
            fallback.append(item.job_id)
            continue
        spec = item.mutations[0]
        if (
            spec.operator_name in _DISALLOWED_OPERATORS
            or _resolve_abs_path(spec.module_path, engine_root) != target_resolved
        ):
            fallback.append(item.job_id)
            continue
        args_dict = dict(spec.operator_args)
        key = (spec.operator_name, json.dumps(args_dict, sort_keys=True, default=str))
        entry = grouped.setdefault(key, (args_dict, []))
        entry[1].append((item.job_id, int(spec.occurrence)))
    return (grouped, fallback)


def _try_inline_mutant(
    *,
    orig_tree: ast.Module,
    mut_src: str,
    abs_path: Path,
    import_time_lines: AbstractSet[int],
    mutants_by_path: Mapping[PathKey, list[NodeMutant]],
) -> tuple[PathKey, str, ast.AST] | None:
    try:
        mut_tree = ast.parse(mut_src, filename=str(abs_path))
    except SyntaxError:
        return None
    diff = _find_lowest_diff(orig_tree, mut_tree)
    if diff is None:
        return None
    path, orig_node, mut_node = diff
    kind = _classify_diff(orig_tree, path, orig_node, mut_node, import_time_lines)
    if kind is None or len(mutants_by_path.get(path, ())) >= _MAX_MUTANTS_PER_NODE:
        return None
    return (path, kind, mut_node)


def _process_operator_group(
    *,
    op_name: str,
    op_args: Mapping[str, Any],
    jobs: Sequence[tuple[str, int]],
    parso_tree: Any,
    orig_src: str,
    orig_tree: ast.Module,
    abs_path: Path,
    engine_root: Path,
    import_time_lines: AbstractSet[int],
    mutants_by_path: dict[PathKey, list[NodeMutant]],
    mutant_id_by_job: dict[str, int],
    diffs_by_job: dict[str, str],
    fallback: list[str],
    next_mid: int,
) -> int:
    import cosmic_ray.plugins

    operator = cosmic_ray.plugins.get_operator(op_name)(**op_args)
    needed_occs = {occ for _, occ in jobs}
    occ_nodes = _index_parso_positions(parso_tree, operator, needed_occs)
    for job_id, occ in jobs:
        hit = occ_nodes.get(occ)
        if hit is None or _parso_node_overlaps_import_lines(hit[0], import_time_lines):
            fallback.append(job_id)
            continue
        mut_src = _mutate_parso_node(parso_tree, hit[0], hit[1], operator)
        if mut_src is None:
            fallback.append(job_id)
            continue
        inlined = _try_inline_mutant(
            orig_tree=orig_tree,
            mut_src=mut_src,
            abs_path=abs_path,
            import_time_lines=import_time_lines,
            mutants_by_path=mutants_by_path,
        )
        if inlined is None:
            fallback.append(job_id)
            continue
        path, kind, mut_node = inlined
        mutant_id_by_job[job_id] = next_mid
        diffs_by_job[job_id] = _make_single_diff(orig_src, mut_src, abs_path, engine_root)
        mutants_by_path.setdefault(path, []).append((next_mid, kind, copy.deepcopy(mut_node)))
        next_mid += 1
    return next_mid


def _empty_schemata(module_name: str, abs_path: Path, is_pkg: bool, items: Sequence[_WorkItemLike]) -> CompiledSchemata:
    return CompiledSchemata(
        module_name=module_name,
        abs_path=abs_path.resolve(),
        is_pkg=is_pkg,
        schemata_source="",
        mutant_id_by_job={},
        diffs_by_job={},
        fallback_job_ids=tuple(item.job_id for item in items),
    )


def compile_module_schemata(
    abs_path: Path,
    items: Sequence[_WorkItemLike],
    *,
    engine_root: Path,
    import_time_lines: AbstractSet[int] = frozenset(),
) -> CompiledSchemata:
    """Compile inline-expressible single-mutation items for one module into a mutant schemata source string."""
    from cosmic_ray.util import read_python_source

    resolved = abs_path.resolve()
    module_name, is_pkg = _module_identity(resolved, engine_root)
    if not items or not resolved.is_file():
        return _empty_schemata(module_name, resolved, is_pkg, items)
    orig_src = str(read_python_source(resolved))
    try:
        orig_tree = ast.parse(orig_src, filename=str(resolved))
    except SyntaxError:
        return _empty_schemata(module_name, resolved, is_pkg, items)
    if _uses_reserved_names(orig_tree):
        return _empty_schemata(module_name, resolved, is_pkg, items)

    grouped, fallback = _group_eligible_specs(items, resolved, engine_root)
    if not grouped:
        return _empty_schemata(module_name, resolved, is_pkg, items)

    parso_mod: Any = importlib.import_module("parso")
    parso_tree = parso_mod.parse(orig_src)
    mutants_by_path: dict[PathKey, list[NodeMutant]] = {}
    mutant_id_by_job: dict[str, int] = {}
    diffs_by_job: dict[str, str] = {}
    next_mid = 1
    for (op_name, _), (op_args, jobs) in grouped.items():
        next_mid = _process_operator_group(
            op_name=op_name,
            op_args=op_args,
            jobs=jobs,
            parso_tree=parso_tree,
            orig_src=orig_src,
            orig_tree=orig_tree,
            abs_path=resolved,
            engine_root=engine_root,
            import_time_lines=import_time_lines,
            mutants_by_path=mutants_by_path,
            mutant_id_by_job=mutant_id_by_job,
            diffs_by_job=diffs_by_job,
            fallback=fallback,
            next_mid=next_mid,
        )
    if not mutant_id_by_job:
        return _empty_schemata(module_name, resolved, is_pkg, items)

    rewritten = copy.deepcopy(orig_tree)
    _rewrite_node(rewritten, (), mutants_by_path)
    _inject_schemata_header(rewritten)
    ast.fix_missing_locations(rewritten)
    try:
        schemata_src = ast.unparse(rewritten) + "\n"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            compile(schemata_src, str(resolved), "exec")
    except (SyntaxError, ValueError, RecursionError):
        return _empty_schemata(module_name, resolved, is_pkg, items)

    return CompiledSchemata(
        module_name=module_name,
        abs_path=resolved,
        is_pkg=is_pkg,
        schemata_source=schemata_src,
        mutant_id_by_job=mutant_id_by_job,
        diffs_by_job=diffs_by_job,
        fallback_job_ids=tuple(fallback),
    )
