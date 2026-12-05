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


def _has_settings_obj(expr: ast.expr) -> bool:
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        if cur.attr == "_settings_obj":
            return True
        cur = cur.value
    return False


def _is_internals_path(dotted: str) -> bool:
    return dotted == "splink.internals" or dotted.startswith("splink.internals.")


def _check_splink_path(path: str, lineno: int, allow_internals: bool, rel: str, issues: list[str], missing_label: str) -> bool:
    if _is_internals_path(path) and not allow_internals:
        issues.append(f"{rel}:{lineno}: forbidden splink.internals import '{path}' outside splink_layer/_compat.py")
    if _lookup_splink_symbol(path) is None:
        issues.append(f"{rel}:{lineno}: missing {missing_label} '{path}'")
        return False
    return True


def _collect_import_node(node: ast.Import, allow_internals: bool, rel: str, issues: list[str], aliases: dict[str, str]) -> None:
    for item in node.names:
        if item.name != "splink" and not item.name.startswith("splink."):
            continue
        if _check_splink_path(item.name, node.lineno, allow_internals, rel, issues, "Splink module"):
            aliases[item.asname or "splink"] = item.name if item.asname else "splink"


def _collect_import_from_node(node: ast.ImportFrom, allow_internals: bool, rel: str, issues: list[str], aliases: dict[str, str]) -> None:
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


def _builtin_attr_fn_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name) and func.id in _ATTR_BUILTINS:
        return func.id
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "builtins" and func.attr in _ATTR_BUILTINS:
        return func.attr
    return None


def _check_builtin_attr_call(node: ast.Call, aliases: dict[str, str], allow_internals: bool, rel: str, issues: list[str]) -> None:
    fn = _builtin_attr_fn_name(node.func)
    if fn is None or not node.args:
        return
    arg0 = node.args[0]
    lit = node.args[1].value if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str) else None
    if fn in {"setattr", "delattr"}:
        if sp := _resolve_path(arg0, aliases):
            issues.append(f"{rel}:{node.lineno}: forbidden {fn} on Splink object '{sp}'")
        if lit == "_settings_obj" or _has_settings_obj(arg0):
            issues.append(f"{rel}:{node.lineno}: forbidden {fn} on '_settings_obj'")
    elif not allow_internals and lit == "_settings_obj":
        issues.append(f"{rel}:{node.lineno}: forbidden '_settings_obj' access outside splink_layer/_compat.py")


def _check_call_node(node: ast.Call, aliases: dict[str, str], allow_internals: bool, rel: str, issues: list[str]) -> None:
    _check_builtin_attr_call(node, aliases, allow_internals, rel, issues)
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


def _check_settings_obj_attr(node: ast.Attribute, is_write: bool, allow_internals: bool, rel: str, issues: list[str]) -> None:
    if node.attr == "_settings_obj":
        if is_write:
            issues.append(f"{rel}:{node.lineno}: forbidden mutation of '_settings_obj'")
        elif not allow_internals:
            issues.append(f"{rel}:{node.lineno}: forbidden '_settings_obj' access outside splink_layer/_compat.py")
    elif is_write and _has_settings_obj(node.value):
        issues.append(f"{rel}:{node.lineno}: forbidden mutation of '_settings_obj' attribute '{node.attr}'")


def _check_attribute_node(node: ast.Attribute, aliases: dict[str, str], allow_internals: bool, rel: str, issues: list[str]) -> None:
    is_write = isinstance(node.ctx, (ast.Store, ast.Del))
    _check_settings_obj_attr(node, is_write, allow_internals, rel, issues)
    if p := _resolve_path(node, aliases):
        if is_write:
            issues.append(f"{rel}:{node.lineno}: forbidden mutation of Splink attribute '{p}'")
        if not allow_internals and _is_internals_path(p):
            issues.append(f"{rel}:{node.lineno}: forbidden splink.internals access '{p}' outside splink_layer/_compat.py")
        if _lookup_splink_symbol(p) is None:
            issues.append(f"{rel}:{node.lineno}: missing Splink attribute '{p}'")


def scan_splink_compat(target_dir: Path) -> list[str]:
    issues: list[str] = []
    for py_file in sorted(target_dir.rglob("*.py")):
        rel = py_file.relative_to(target_dir).as_posix()
        allow_internals = py_file.resolve().as_posix().endswith("splink_layer/_compat.py")
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        nodes = list(ast.walk(tree))
        aliases = _collect_imports(nodes, allow_internals, rel, issues)
        for node in nodes:
            if isinstance(node, ast.Attribute):
                _check_attribute_node(node, aliases, allow_internals, rel, issues)
            elif isinstance(node, ast.Call):
                _check_call_node(node, aliases, allow_internals, rel, issues)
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
