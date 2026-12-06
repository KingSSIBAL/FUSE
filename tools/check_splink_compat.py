"""Static Splink API & quarantine compatibility scanner using stdlib `ast` + `inspect`."""

from __future__ import annotations

import ast
import importlib
import inspect
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any

_DEFAULT_TARGET_DIR = Path(__file__).resolve().parents[1] / "engine" / "src" / "fused_engine"
_KW_KINDS = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
_ATTR_BUILTINS = frozenset({"getattr", "hasattr", "setattr", "delattr"})
_PRIVATE_CONTAINERS = frozenset({"_intermediate_table_cache", "_em_training_sessions", "__dict__"})
_MUTATING_METHODS = frozenset(
    {"append", "clear", "extend", "insert", "pop", "popitem", "remove", "setdefault", "update"}
)
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _lookup_splink_symbol(dotted_path: str) -> Any | None:
    parts = [p for p in dotted_path.split(".") if p]
    if not parts or parts[0] != "splink":
        return None
    for i in range(len(parts), 0, -1):
        with suppress(Exception):
            obj: Any = importlib.import_module(".".join(parts[:i]))
            for attr in parts[i:]:
                if not hasattr(obj, attr):
                    return None
                obj = getattr(obj, attr)
            return obj
    return None


def _resolve_path(expr: ast.expr, aliases: dict[str, str]) -> str | None:
    if isinstance(expr, ast.Name):
        return aliases.get(expr.id)
    if isinstance(expr, ast.Attribute) and (parent := _resolve_path(expr.value, aliases)):
        return f"{parent}.{expr.attr}"
    return None


def _builtin_attr_fn_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name) and func.id in _ATTR_BUILTINS:
        return func.id
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "builtins"
        and func.attr in _ATTR_BUILTINS
    ):
        return func.attr
    return None


def _getattr_literal(expr: ast.expr) -> tuple[ast.expr, str] | None:
    if (
        isinstance(expr, ast.Call)
        and _builtin_attr_fn_name(expr.func) == "getattr"
        and len(expr.args) >= 2
        and isinstance(expr.args[1], ast.Constant)
        and isinstance(expr.args[1].value, str)
    ):
        return expr.args[0], expr.args[1].value
    return None


def _is_get_settings_call(expr: ast.expr) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    return (isinstance(expr.func, ast.Name) and expr.func.id == "get_settings_obj") or (
        isinstance(expr.func, ast.Attribute) and expr.func.attr == "get_settings_obj"
    )


def _has_settings_obj(expr: ast.expr, settings_aliases: set[str] | None = None) -> bool:
    if isinstance(expr, ast.Name):
        return bool(settings_aliases and expr.id in settings_aliases)
    if isinstance(expr, ast.Attribute):
        return expr.attr == "_settings_obj" or _has_settings_obj(expr.value, settings_aliases)
    if isinstance(expr, ast.Subscript):
        return _has_settings_obj(expr.value, settings_aliases)
    if _is_get_settings_call(expr):
        return True
    if isinstance(expr, ast.BoolOp):
        return any(_has_settings_obj(v, settings_aliases) for v in expr.values)
    if (ga := _getattr_literal(expr)) is not None:
        return ga[1] == "_settings_obj" or _has_settings_obj(ga[0], settings_aliases)
    return False


def _is_vars_call(expr: ast.expr) -> bool:
    if not isinstance(expr, ast.Call) or not expr.args:
        return False
    f = expr.func
    return (isinstance(f, ast.Name) and f.id == "vars") or (
        isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "builtins" and f.attr == "vars"
    )


def _private_container_name(expr: ast.expr, container_aliases: dict[str, str]) -> str | None:
    if isinstance(expr, ast.Name):
        return container_aliases.get(expr.id)
    if isinstance(expr, ast.Attribute) and expr.attr in _PRIVATE_CONTAINERS:
        return expr.attr
    if _is_vars_call(expr):
        return "__dict__"
    if isinstance(expr, ast.BoolOp):
        return next(
            (cn for v in expr.values if (cn := _private_container_name(v, container_aliases)) is not None), None
        )
    if (ga := _getattr_literal(expr)) is not None and ga[1] in _PRIVATE_CONTAINERS:
        return ga[1]
    return None


def _target_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for elt in target.elts for n in _target_names(elt)]
    return []


def _unpack_assign(target: ast.expr, value: ast.expr) -> list[tuple[ast.expr, ast.expr]]:
    if (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(value, (ast.Tuple, ast.List))
        and len(target.elts) == len(value.elts)
    ):
        return [pair for t, v in zip(target.elts, value.elts, strict=True) for pair in _unpack_assign(t, v)]
    return [(target, value)]


def _collect_assign_pairs(nodes: list[ast.AST]) -> list[tuple[ast.expr, ast.expr]]:
    pairs: list[tuple[ast.expr, ast.expr]] = []
    for node in nodes:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                pairs.extend(_unpack_assign(tgt, node.value))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            pairs.extend(_unpack_assign(node.target, node.value))
        elif isinstance(node, ast.NamedExpr):
            pairs.append((node.target, node.value))
    return pairs


def _expr_refs_settings(expr: ast.expr, settings_aliases: set[str]) -> bool:
    return any(_has_settings_obj(sub, settings_aliases) for sub in ast.walk(expr) if isinstance(sub, ast.expr))


def _step_tracked_aliases(
    pairs: list[tuple[ast.expr, ast.expr]],
    for_nodes: list[ast.For | ast.AsyncFor | ast.comprehension],
    settings_aliases: set[str],
    container_aliases: dict[str, str],
) -> bool:
    before_s, before_c = len(settings_aliases), dict(container_aliases)
    for tgt, val in pairs:
        names = _target_names(tgt)
        if _has_settings_obj(val, settings_aliases):
            settings_aliases.update(names)
        if (cn := _private_container_name(val, container_aliases)) is not None:
            container_aliases.update(dict.fromkeys(names, cn))
    for fn in for_nodes:
        if _expr_refs_settings(fn.iter, settings_aliases):
            settings_aliases.update(_target_names(fn.target))
    return len(settings_aliases) != before_s or container_aliases != before_c


def _collect_tracked_aliases(
    nodes: list[ast.AST], parent_settings: set[str], parent_containers: dict[str, str]
) -> tuple[set[str], dict[str, str]]:
    settings_aliases = set(parent_settings)
    container_aliases = dict(parent_containers)
    pairs = _collect_assign_pairs(nodes)
    for_nodes: list[ast.For | ast.AsyncFor | ast.comprehension] = [
        n for n in nodes if isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension))
    ]
    while _step_tracked_aliases(pairs, for_nodes, settings_aliases, container_aliases):
        pass
    return settings_aliases, container_aliases


def _is_internals_path(dotted: str) -> bool:
    return dotted == "splink.internals" or dotted.startswith("splink.internals.")


def _check_splink_path(
    path: str, lineno: int, allow_internals: bool, rel: str, issues: list[str], missing_label: str
) -> bool:
    if _is_internals_path(path) and not allow_internals:
        issues.append(f"{rel}:{lineno}: forbidden splink.internals import '{path}' outside splink_layer/_compat.py")
    if _lookup_splink_symbol(path) is None:
        issues.append(f"{rel}:{lineno}: missing {missing_label} '{path}'")
        return False
    return True


def _collect_import_node(
    node: ast.Import, allow_internals: bool, rel: str, issues: list[str], aliases: dict[str, str]
) -> None:
    for item in node.names:
        if item.name != "splink" and not item.name.startswith("splink."):
            continue
        if _check_splink_path(item.name, node.lineno, allow_internals, rel, issues, "Splink module"):
            aliases[item.asname or "splink"] = item.name if item.asname else "splink"


def _collect_import_from_node(
    node: ast.ImportFrom, allow_internals: bool, rel: str, issues: list[str], aliases: dict[str, str]
) -> None:
    mod = node.module
    if node.level != 0 or not mod or (mod != "splink" and not mod.startswith("splink.")):
        return
    if not _check_splink_path(mod, node.lineno, allow_internals, rel, issues, "Splink module"):
        return
    for item in node.names:
        if item.name == "*":
            continue
        full = f"{mod}.{item.name}"
        if _check_splink_path(full, node.lineno, allow_internals, rel, issues, "Splink symbol"):
            aliases[item.asname or item.name] = full


def _collect_imports(nodes: list[ast.AST], allow_internals: bool, rel: str, issues: list[str]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            _collect_import_node(node, allow_internals, rel, issues, aliases)
        elif isinstance(node, ast.ImportFrom):
            _collect_import_from_node(node, allow_internals, rel, issues, aliases)
    return aliases


def _check_builtin_attr_call(
    node: ast.Call,
    aliases: dict[str, str],
    settings_aliases: set[str],
    container_aliases: dict[str, str],
    allow_internals: bool,
    rel: str,
    issues: list[str],
) -> None:
    fn = _builtin_attr_fn_name(node.func)
    if fn is None or not node.args:
        return
    arg0 = node.args[0]
    lit = (
        node.args[1].value
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)
        else None
    )
    if fn in {"setattr", "delattr"}:
        if sp := _resolve_path(arg0, aliases):
            issues.append(f"{rel}:{node.lineno}: forbidden {fn} on Splink object '{sp}'")
        if lit == "_settings_obj" or _has_settings_obj(arg0, settings_aliases):
            issues.append(f"{rel}:{node.lineno}: forbidden {fn} on '_settings_obj'")
        if lit in _PRIVATE_CONTAINERS:
            issues.append(f"{rel}:{node.lineno}: forbidden {fn} on '{lit}'")
        elif (cn := _private_container_name(arg0, container_aliases)) is not None:
            issues.append(f"{rel}:{node.lineno}: forbidden {fn} on '{cn}'")
    elif not allow_internals and lit == "_settings_obj":
        issues.append(f"{rel}:{node.lineno}: forbidden '_settings_obj' access outside splink_layer/_compat.py")


def _check_mutating_method_call(
    node: ast.Call, settings_aliases: set[str], container_aliases: dict[str, str], rel: str, issues: list[str]
) -> None:
    if not isinstance(node.func, ast.Attribute) or node.func.attr not in _MUTATING_METHODS:
        return
    recv = node.func.value
    if isinstance(recv, ast.Attribute) and recv.attr == "__dict__":
        issues.append(f"{rel}:{node.lineno}: forbidden mutation of '__dict__' via '.{node.func.attr}()'")
    elif _has_settings_obj(recv, settings_aliases):
        issues.append(f"{rel}:{node.lineno}: forbidden mutation of '_settings_obj' via '.{node.func.attr}()'")
    elif (cn := _private_container_name(recv, container_aliases)) is not None:
        issues.append(f"{rel}:{node.lineno}: forbidden mutation of '{cn}' via '.{node.func.attr}()'")


def _check_call_node(
    node: ast.Call,
    aliases: dict[str, str],
    settings_aliases: set[str],
    container_aliases: dict[str, str],
    allow_internals: bool,
    rel: str,
    issues: list[str],
) -> None:
    _check_builtin_attr_call(node, aliases, settings_aliases, container_aliases, allow_internals, rel, issues)
    _check_mutating_method_call(node, settings_aliases, container_aliases, rel, issues)
    if not (cp := _resolve_path(node.func, aliases)) or not callable(target := _lookup_splink_symbol(cp)):
        return
    with suppress(TypeError, ValueError):
        sig = inspect.signature(target)
        if any(pm.kind == inspect.Parameter.VAR_KEYWORD for pm in sig.parameters.values()):
            return
        accepted = {n for n, pm in sig.parameters.items() if n != "self" and pm.kind in _KW_KINDS}
        for kw in node.keywords:
            if kw.arg and kw.arg not in accepted:
                issues.append(f"{rel}:{node.lineno}: unsupported keyword argument '{kw.arg}' in call to '{cp}'")


def _check_settings_obj_attr(
    node: ast.Attribute, is_write: bool, settings_aliases: set[str], allow_internals: bool, rel: str, issues: list[str]
) -> None:
    if node.attr == "_settings_obj":
        if is_write:
            issues.append(f"{rel}:{node.lineno}: forbidden mutation of '_settings_obj'")
        elif not allow_internals:
            issues.append(f"{rel}:{node.lineno}: forbidden '_settings_obj' access outside splink_layer/_compat.py")
    elif is_write and node.attr in _PRIVATE_CONTAINERS:
        issues.append(f"{rel}:{node.lineno}: forbidden mutation of '{node.attr}'")
    elif is_write and _has_settings_obj(node.value, settings_aliases):
        issues.append(f"{rel}:{node.lineno}: forbidden mutation of '_settings_obj' attribute '{node.attr}'")


def _check_attribute_node(
    node: ast.Attribute,
    aliases: dict[str, str],
    settings_aliases: set[str],
    allow_internals: bool,
    rel: str,
    issues: list[str],
) -> None:
    is_write = isinstance(node.ctx, (ast.Store, ast.Del))
    _check_settings_obj_attr(node, is_write, settings_aliases, allow_internals, rel, issues)
    if p := _resolve_path(node, aliases):
        if is_write:
            issues.append(f"{rel}:{node.lineno}: forbidden mutation of Splink attribute '{p}'")
        if not allow_internals and _is_internals_path(p):
            issues.append(
                f"{rel}:{node.lineno}: forbidden splink.internals access '{p}' outside splink_layer/_compat.py"
            )
        if _lookup_splink_symbol(p) is None:
            issues.append(f"{rel}:{node.lineno}: missing Splink attribute '{p}'")


def _check_subscript_node(
    node: ast.Subscript, settings_aliases: set[str], container_aliases: dict[str, str], rel: str, issues: list[str]
) -> None:
    if not isinstance(node.ctx, (ast.Store, ast.Del)):
        return
    if isinstance(node.value, ast.Attribute) and node.value.attr == "__dict__":
        issues.append(f"{rel}:{node.lineno}: forbidden mutation of '__dict__'")
    elif _has_settings_obj(node.value, settings_aliases):
        issues.append(f"{rel}:{node.lineno}: forbidden mutation of '_settings_obj' item")
    elif (cn := _private_container_name(node.value, container_aliases)) is not None:
        issues.append(f"{rel}:{node.lineno}: forbidden mutation of '{cn}'")


def _enclosing_scope_exprs(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> list[ast.AST]:
    exprs: list[ast.AST] = list(node.decorator_list)
    if isinstance(node, ast.ClassDef):
        exprs.extend(node.bases)
        exprs.extend(node.keywords)
    else:
        exprs.extend(node.args.defaults)
        exprs.extend(d for d in node.args.kw_defaults if d is not None)
    return exprs


def _scope_walk(
    body: list[ast.stmt],
) -> tuple[list[ast.AST], list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef]]:
    nodes: list[ast.AST] = []
    nested: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef] = []
    stack: list[ast.AST] = list(body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, _SCOPE_NODES):
            nested.append(cur)
            stack.extend(_enclosing_scope_exprs(cur))
            continue
        nodes.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return nodes, nested


def _check_aug_assign(
    node: ast.AugAssign, settings_aliases: set[str], container_aliases: dict[str, str], rel: str, issues: list[str]
) -> None:
    if not isinstance(node.target, ast.Name):
        return
    if cn := container_aliases.get(node.target.id):
        issues.append(f"{rel}:{node.lineno}: forbidden mutation of '{cn}'")
    elif node.target.id in settings_aliases:
        issues.append(f"{rel}:{node.lineno}: forbidden mutation of '_settings_obj'")


def _scan_scope(
    body: list[ast.stmt],
    aliases: dict[str, str],
    allow_internals: bool,
    rel: str,
    issues: list[str],
    parent_settings: set[str],
    parent_containers: dict[str, str],
) -> None:
    nodes, nested = _scope_walk(body)
    settings_aliases, container_aliases = _collect_tracked_aliases(nodes, parent_settings, parent_containers)
    for node in nodes:
        if isinstance(node, ast.Attribute):
            _check_attribute_node(node, aliases, settings_aliases, allow_internals, rel, issues)
        elif isinstance(node, ast.Call):
            _check_call_node(node, aliases, settings_aliases, container_aliases, allow_internals, rel, issues)
        elif isinstance(node, ast.Subscript):
            _check_subscript_node(node, settings_aliases, container_aliases, rel, issues)
        elif isinstance(node, ast.AugAssign):
            _check_aug_assign(node, settings_aliases, container_aliases, rel, issues)
    for child in nested:
        _scan_scope(child.body, aliases, allow_internals, rel, issues, settings_aliases, container_aliases)


def scan_splink_compat(target_dir: Path) -> list[str]:
    issues: list[str] = []
    for py_file in sorted(target_dir.rglob("*.py")):
        rel = py_file.relative_to(target_dir).as_posix()
        allow_internals = py_file.resolve().as_posix().endswith("splink_layer/_compat.py")
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        aliases = _collect_imports(list(ast.walk(tree)), allow_internals, rel, issues)
        _scan_scope(tree.body, aliases, allow_internals, rel, issues, set(), {})
    return sorted(dict.fromkeys(issues))


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    target_dir = Path(args[0]).resolve() if args else _DEFAULT_TARGET_DIR
    if not target_dir.is_dir():
        sys.stderr.write(f"ERROR: target directory does not exist: {target_dir}\n")
        return 1
    if issues := scan_splink_compat(target_dir):
        sys.stderr.write(f"Splink compatibility check FAILED ({len(issues)} issue(s)):\n")
        sys.stderr.writelines(f"  - {i}\n" for i in issues)
        return 1
    sys.stdout.write(f"Splink compatibility check PASSED ({target_dir})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
