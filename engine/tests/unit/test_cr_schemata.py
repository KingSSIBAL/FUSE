"""Unit tests for tools/cr_schemata.py mutant schemata compiler."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cosmic_ray.plugins as cr_plugins
from cosmic_ray.mutating import MutationVisitor

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_tool(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / "tools" / filename)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True)
class _Spec:
    module_path: Path
    operator_name: str
    occurrence: int
    operator_args: dict[str, Any]


@dataclass(frozen=True)
class _Item:
    job_id: str
    mutations: tuple[_Spec, ...]


def _exec_module(src: str, name: str, env_mid: str | None = None) -> types.ModuleType:
    prev = os.environ.get("_FUSE_MUTANT_ID")
    if env_mid is not None:
        os.environ["_FUSE_MUTANT_ID"] = env_mid
    try:
        mod = types.ModuleType(name)
        exec(compile(src, f"<{name}>", "exec"), mod.__dict__)  # noqa: S102
        return mod
    finally:
        if prev is None:
            os.environ.pop("_FUSE_MUTANT_ID", None)
        else:
            os.environ["_FUSE_MUTANT_ID"] = prev


def _make_pkg(tmp_path: Path, src: str, rel: str = "src/syn_pkg/mod.py") -> tuple[Path, Path]:
    eng = tmp_path / "engine"
    mod_file = eng / rel
    mod_file.parent.mkdir(parents=True, exist_ok=True)
    (mod_file.parent / "__init__.py").write_text("", encoding="utf-8")
    mod_file.write_text(src, encoding="utf-8")
    return (eng, mod_file)


def test_schemata_matches_cosmic_ray_across_all_inline_operator_families(tmp_path: Path) -> None:
    """Verify schemata matches MutationVisitor semantics and diffs across numeric, op, boolean, unary, and break/continue mutants."""
    sch = _load_tool("fuse_test_sch_ops", "cr_schemata.py")
    cov = _load_tool("fuse_test_cov_ops", "cr_cov_select.py")
    fork_mod = _load_tool("fuse_test_fork_ops", "run_mutation_fork.py")

    src = (
        '"""Sample module docstring."""\n'
        "from __future__ import annotations\n\n"
        "def num_op(x: int) -> int:\n"
        "    return x + 10\n\n"
        "def cmp_op(x: int, y: int) -> bool:\n"
        "    return x > y\n\n"
        "def unary_op(x: int, flag: bool) -> tuple[int, bool]:\n"
        "    return (-x, not flag)\n\n"
        "def add_not_op(a: bool, b: bool) -> int:\n"
        "    if a or b:\n"
        "        return 1\n"
        "    return 0\n\n"
        "def bool_ops(a: bool, b: bool) -> tuple[bool, bool, bool]:\n"
        "    return (True, False, a and b)\n\n"
        "def loop_op(items: list[int]) -> list[int]:\n"
        "    out: list[int] = []\n"
        "    for v in items:\n"
        "        if v == 2:\n"
        "            break\n"
        "        if v == 1:\n"
        "            continue\n"
        "        out.append(v)\n"
        "    return out\n"
    )
    eng, mod_file = _make_pkg(tmp_path, src)
    rel = mod_file.relative_to(eng)
    cases = (
        ("j_num_plus", "core/NumberReplacer", 0),
        ("j_num_minus", "core/NumberReplacer", 1),
        ("j_bin_sub", "core/ReplaceBinaryOperator_Add_Sub", 0),
        ("j_cmp_lte", "core/ReplaceComparisonOperator_Gt_LtE", 0),
        ("j_unary_uadd", "core/ReplaceUnaryOperator_USub_UAdd", 0),
        ("j_unary_del_not", "core/ReplaceUnaryOperator_Delete_Not", 0),
        ("j_add_not", "core/AddNot", 0),
        ("j_t2f", "core/ReplaceTrueWithFalse", 0),
        ("j_f2t", "core/ReplaceFalseWithTrue", 0),
        ("j_and2or", "core/ReplaceAndWithOr", 0),
        ("j_or2and", "core/ReplaceOrWithAnd", 0),
        ("j_brk2cnt", "core/ReplaceBreakWithContinue", 0),
        ("j_cnt2brk", "core/ReplaceContinueWithBreak", 0),
    )
    items = [_Item(jid, (_Spec(rel, op, occ, {}),)) for jid, op, occ in cases]
    compiled = sch.compile_module_schemata(
        mod_file, items, engine_root=eng, import_time_lines=cov.build_import_time_lines(mod_file)
    )
    assert compiled.fallback_job_ids == ()
    assert set(compiled.mutant_id_by_job) == {jid for jid, _, _ in cases}
    assert compiled.schemata_source.index("from __future__ import annotations") < compiled.schemata_source.index(
        "_FUSE_ACTIVE_MUTANT_ID"
    )

    def _eval_all(m: types.ModuleType) -> tuple[Any, ...]:
        return (
            m.num_op(5),
            m.cmp_op(3, 5),
            m.cmp_op(5, 5),
            m.unary_op(4, True),
            m.add_not_op(False, True),
            m.add_not_op(True, False),
            m.bool_ops(True, False),
            m.loop_op([0, 1, 2, 3]),
        )

    orig_mod = _exec_module(src, "orig_ops")
    sch_mod = _exec_module(compiled.schemata_source, "sch_ops", env_mid="0")
    assert sch_mod.__doc__ == "Sample module docstring."
    assert _eval_all(sch_mod) == _eval_all(orig_mod)

    for jid, op_name, occ in cases:
        op = cr_plugins.get_operator(op_name)()
        ref_src = MutationVisitor.mutate_code(src, op, occ)
        assert ref_src is not None
        expected_diff = fork_mod.make_unified_diff({mod_file.resolve(): (src, ref_src)}, eng)
        assert compiled.diffs_by_job[jid] == expected_diff

        ref_mod = _exec_module(ref_src, f"ref_{jid}")
        sch_mod._fuse_set_mutant_id(compiled.mutant_id_by_job[jid])
        assert _eval_all(sch_mod) == _eval_all(ref_mod), f"Mismatch for {jid} ({op_name})"
    sch_mod._fuse_set_mutant_id(0)
    assert _eval_all(sch_mod) == _eval_all(orig_mod)


def test_schemata_same_node_multiple_mutants_nested_and_short_circuit(tmp_path: Path) -> None:
    """Verify multiple mutants on the same node, nested child mutants (no double-mutation), and short-circuiting."""
    sch = _load_tool("fuse_test_sch_nested", "cr_schemata.py")
    src = (
        "def expr(a: int, b: int, c: int) -> int:\n"
        "    return (a + b) * c\n\n"
        "def guarded(flag: bool, log: list[str]) -> bool:\n"
        "    return flag and (log.append('hit') is None)\n"
    )
    eng, mod_file = _make_pkg(tmp_path, src)
    rel = mod_file.relative_to(eng)
    items = [
        _Item("j_add_sub", (_Spec(rel, "core/ReplaceBinaryOperator_Add_Sub", 0, {}),)),
        _Item("j_add_mul", (_Spec(rel, "core/ReplaceBinaryOperator_Add_Mul", 0, {}),)),
        _Item("j_mul_add", (_Spec(rel, "core/ReplaceBinaryOperator_Mul_Add", 0, {}),)),
        _Item("j_mul_sub", (_Spec(rel, "core/ReplaceBinaryOperator_Mul_Sub", 0, {}),)),
        _Item("j_and_or", (_Spec(rel, "core/ReplaceAndWithOr", 0, {}),)),
        _Item("j_is_isnot", (_Spec(rel, "core/ReplaceComparisonOperator_Is_IsNot", 0, {}),)),
    ]
    compiled = sch.compile_module_schemata(mod_file, items, engine_root=eng)
    assert compiled.fallback_job_ids == ()
    mod = _exec_module(compiled.schemata_source, "sch_nested", env_mid="0")

    assert mod.expr(2, 3, 4) == 20
    mod._fuse_set_mutant_id(compiled.mutant_id_by_job["j_add_sub"])
    assert mod.expr(2, 3, 4) == -4
    mod._fuse_set_mutant_id(compiled.mutant_id_by_job["j_add_mul"])
    assert mod.expr(2, 3, 4) == 24
    mod._fuse_set_mutant_id(compiled.mutant_id_by_job["j_mul_add"])
    assert mod.expr(2, 3, 4) == 9
    mod._fuse_set_mutant_id(compiled.mutant_id_by_job["j_mul_sub"])
    assert mod.expr(2, 3, 4) == 1

    # Short-circuit invariants
    log0: list[str] = []
    mod._fuse_set_mutant_id(0)
    assert mod.guarded(False, log0) is False
    assert log0 == []

    log_or: list[str] = []
    mod._fuse_set_mutant_id(compiled.mutant_id_by_job["j_and_or"])
    assert mod.guarded(True, log_or) is True
    assert log_or == []

    log_sc: list[str] = []
    mod._fuse_set_mutant_id(compiled.mutant_id_by_job["j_is_isnot"])
    assert mod.guarded(False, log_sc) is False
    assert log_sc == []
    assert mod.guarded(True, log_sc) is False
    assert log_sc == ["hit"]


def test_schemata_excludes_import_time_disallowed_patterns_shadowing_and_syntax_errors(tmp_path: Path) -> None:
    """Verify import-time, decorator, signature, match pattern, disallowed operators, shadowing, and syntax errors fall back."""
    sch = _load_tool("fuse_test_sch_fb", "cr_schemata.py")
    cov = _load_tool("fuse_test_cov_fb", "cr_cov_select.py")

    src = (
        "TOP = 1 + 2\n"
        "def dec(v: int):\n"
        "    return lambda fn: fn\n\n"
        "class Box:\n"
        "    CLS_V = 3 + 4\n"
        "    @dec(5 + 6)\n"
        "    def method(self, x: int = 7 + 8) -> int:\n"
        "        try:\n"
        "            for i in range(x):\n"
        "                match i:\n"
        "                    case 1:\n"
        "                        return i + 9\n"
        "        except ValueError:\n"
        "            return 0\n"
        "        return x\n"
    )
    eng, mod_file = _make_pkg(tmp_path, src)
    rel = mod_file.relative_to(eng)
    # Add occurrences: 0=TOP(1+2), 1=CLS_V(3+4), 2=@dec(5+6), 3=default(7+8), 4=body(i+9)
    # Number occurrences: case 1 is NumberReplacer occ for literal '1' inside match pattern
    items = [
        _Item("j_top", (_Spec(rel, "core/ReplaceBinaryOperator_Add_Sub", 0, {}),)),
        _Item("j_cls", (_Spec(rel, "core/ReplaceBinaryOperator_Add_Sub", 1, {}),)),
        _Item("j_dec_expr", (_Spec(rel, "core/ReplaceBinaryOperator_Add_Sub", 2, {}),)),
        _Item("j_sig_default", (_Spec(rel, "core/ReplaceBinaryOperator_Add_Sub", 3, {}),)),
        _Item("j_body_ok", (_Spec(rel, "core/ReplaceBinaryOperator_Add_Sub", 4, {}),)),
        _Item("j_rm_dec", (_Spec(rel, "core/RemoveDecorator", 0, {}),)),
        _Item("j_exc", (_Spec(rel, "core/ExceptionReplacer", 0, {}),)),
        _Item("j_zero_for", (_Spec(rel, "core/ZeroIterationForLoop", 0, {}),)),
        _Item(
            "j_multi",
            (_Spec(rel, "core/ReplaceBinaryOperator_Add_Sub", 4, {}), _Spec(rel, "core/NumberReplacer", 0, {})),
        ),
    ]
    # Find occurrence index of '1' in `case 1:`
    num_op = cr_plugins.get_operator("core/NumberReplacer")()
    parso_mod: Any = importlib.import_module("parso")
    base_node_cls: Any = importlib.import_module("parso.tree").BaseNode
    ptree = parso_mod.parse(src)
    match_occ = -1
    seen = 0

    def _find_match_num(node: Any) -> None:
        nonlocal match_occ, seen
        for pos in num_op.mutation_positions(node):
            if pos[0][0] == 12 and match_occ < 0:
                match_occ = seen
            seen += 1
        if isinstance(node, base_node_cls):
            for ch in node.children:
                _find_match_num(ch)

    _find_match_num(ptree)
    assert match_occ >= 0
    items.append(_Item("j_match_pat", (_Spec(rel, "core/NumberReplacer", match_occ, {}),)))

    compiled = sch.compile_module_schemata(
        mod_file, items, engine_root=eng, import_time_lines=cov.build_import_time_lines(mod_file)
    )
    assert list(compiled.mutant_id_by_job.keys()) == ["j_body_ok"]
    expected_fb = {
        "j_top",
        "j_cls",
        "j_dec_expr",
        "j_sig_default",
        "j_rm_dec",
        "j_exc",
        "j_zero_for",
        "j_multi",
        "j_match_pat",
    }
    assert set(compiled.fallback_job_ids) == expected_fb

    # Shadowed reserved name -> entire module falls back
    eng2, mod_shadow = _make_pkg(
        tmp_path / "shadow", "_FUSE_ACTIVE_MUTANT_ID = 0\ndef f(x: int) -> int:\n    return x + 1\n"
    )
    c_shadow = sch.compile_module_schemata(
        mod_shadow,
        [_Item("j_s", (_Spec(mod_shadow.relative_to(eng2), "core/ReplaceBinaryOperator_Add_Sub", 0, {}),))],
        engine_root=eng2,
    )
    assert c_shadow.mutant_id_by_job == {}
    assert c_shadow.fallback_job_ids == ("j_s",)

    # Broken syntax in source -> fail closed (empty schemata, 100% fallback)
    eng3, mod_bad = _make_pkg(tmp_path / "bad", "def broken(:\n    return 1 + 2\n")
    c_bad = sch.compile_module_schemata(
        mod_bad,
        [_Item("j_b", (_Spec(mod_bad.relative_to(eng3), "core/ReplaceBinaryOperator_Add_Sub", 0, {}),))],
        engine_root=eng3,
    )
    assert c_bad.mutant_id_by_job == {}
    assert c_bad.fallback_job_ids == ("j_b",)


def test_schemata_env_propagates_to_subprocess_via_sitecustomize(tmp_path: Path) -> None:
    """Verify _FUSE_MUTANT_ID propagates into test-spawned subprocesses through sitecustomize.py overlay."""
    sch = _load_tool("fuse_test_sch_subproc", "cr_schemata.py")
    fork_mod = _load_tool("fuse_test_fork_subproc", "run_mutation_fork.py")

    src = "def score(x: int) -> int:\n    return x + 10\n"
    eng, mod_file = _make_pkg(tmp_path, src, rel="src/sub_sch_pkg/calc.py")
    rel = mod_file.relative_to(eng)
    item = _Item("j_sub", (_Spec(rel, "core/ReplaceBinaryOperator_Add_Sub", 0, {}),))
    compiled = sch.compile_module_schemata(mod_file, [item], engine_root=eng)
    mid = compiled.mutant_id_by_job["j_sub"]

    ov_dir = tmp_path / "overlay"
    ov_dir.mkdir()
    mut_file = ov_dir / "mut_0.py"
    mut_file.write_text(compiled.schemata_source, encoding="utf-8")
    manifest = {compiled.module_name: {"orig_path": str(compiled.abs_path), "mut_path": str(mut_file), "is_pkg": False}}
    (ov_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (ov_dir / "sitecustomize.py").write_text(fork_mod._SITECUSTOMIZE_SRC, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ov_dir), str((eng / "src").resolve())])
    cmd = [sys.executable, "-c", "from sub_sch_pkg import calc; print(calc.score(5))"]

    env["_FUSE_MUTANT_ID"] = "0"
    p0 = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert p0.returncode == 0, p0.stderr
    assert p0.stdout.strip() == "15"

    env["_FUSE_MUTANT_ID"] = str(mid)
    p1 = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    assert p1.returncode == 0, p1.stderr
    assert p1.stdout.strip() == "-5"


def test_schemata_real_engine_module_compile_rate() -> None:
    """Verify schemata compiles cleanly with >75% post-filter inline rate on a real engine module."""
    sch = _load_tool("fuse_test_sch_real", "cr_schemata.py")
    cov = _load_tool("fuse_test_cov_real", "cr_cov_select.py")
    flt = _load_tool("fuse_test_flt_real", "cr_filter_annotations.py")

    eng = (_REPO_ROOT / "engine").resolve()
    rel = Path("src/fused_engine/review/sampling.py")
    target = (eng / rel).resolve()
    src = target.read_text(encoding="utf-8")
    uneval = flt.collect_unevaluated_spans(target)
    parso_mod: Any = importlib.import_module("parso")
    base_node_cls: Any = importlib.import_module("parso.tree").BaseNode
    ptree = parso_mod.parse(src)

    items: list[_Item] = []
    jid = 0
    for op_name in sorted(cr_plugins.operator_names()):
        if op_name in ("core/VariableInserter", "core/VariableReplacer"):
            continue
        op = cr_plugins.get_operator(op_name)()
        occ = 0

        def _walk(node: Any, *, cur_op: Any = op, cur_name: str = op_name) -> None:
            nonlocal jid, occ
            for start, end in cur_op.mutation_positions(node):
                if not any(a <= start and end <= b for a, b in uneval):
                    items.append(_Item(f"j{jid}", (_Spec(rel, cur_name, occ, {}),)))
                    jid += 1
                occ += 1
            if isinstance(node, base_node_cls):
                for ch in node.children:
                    _walk(ch)

        _walk(ptree)

    compiled = sch.compile_module_schemata(
        target, items, engine_root=eng, import_time_lines=cov.build_import_time_lines(target)
    )
    inlined = len(compiled.mutant_id_by_job)
    fallback = len(compiled.fallback_job_ids)
    assert inlined + fallback == len(items)
    assert not (set(compiled.mutant_id_by_job) & set(compiled.fallback_job_ids))
    assert inlined / len(items) >= 0.75
