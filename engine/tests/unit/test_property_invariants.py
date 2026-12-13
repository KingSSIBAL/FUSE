"""Hypothesis property-based invariant and Golden sqlglot AST suite (TDD §12)."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Any, get_args
from uuid import uuid4

from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Iterator

import duckdb
import pytest
import sqlglot
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.orm import Session
from sqlglot import exp

from fused_engine import profile as _profile
from fused_engine import schemas as _schemas
from fused_engine.blocking import split_top_level_or_rules, validate_blocking_sql
from fused_engine.comparisons import list_builtin_templates
from fused_engine.normalize import (
    DISTINCT_EVAL_OPS,
    NON_SPILLABLE_FUNCS,
    STEP_ALIASES,
    STEP_REGISTRY,
    MacroCompiler,
    escape_literal,
)
from fused_engine.schemas import FuseBaseModel, HistogramBucket, MacroDefinition, MacroStep
from fused_engine.splink_layer.settings import build_splink_comparison
from fused_engine.splink_layer.training import clamp_linker_probabilities
from fused_engine.sqlutil import (
    ReadOnlySQLViolationError,
    escape_identifier,
    unquote_identifier,
    validate_read_only_sql,
    validate_where_clause,
)
from fused_engine.storage.database import create_sqlite_engine, init_db
from fused_engine.storage.models import Label, LabelSet
from fused_engine.training import _clamp_settings_probabilities

_ = (_profile, _schemas)

pytestmark = pytest.mark.unit

_PROP_SETTINGS = settings(max_examples=capped_examples(50), deadline=None)


def _iter_concrete_fuse_models() -> tuple[type[FuseBaseModel], ...]:
    found: list[type[FuseBaseModel]] = []
    pending: list[type[FuseBaseModel]] = [*FuseBaseModel.__subclasses__()]
    seen: set[type[FuseBaseModel]] = {FuseBaseModel}
    while pending:
        subcls = pending.pop()
        if subcls in seen:
            continue
        seen.add(subcls)
        pending.extend(subcls.__subclasses__())
        if subcls.__module__.startswith("fused_engine.") and not getattr(
            subcls, "__pydantic_generic_metadata__", {}
        ).get("parameters"):
            found.append(subcls)
    return tuple(sorted(found, key=lambda c: c.__name__))


_CONCRETE_FUSE_MODELS: tuple[type[FuseBaseModel], ...] = _iter_concrete_fuse_models()
_EXTRA_FORBID_MODELS: tuple[type[FuseBaseModel], ...] = tuple(
    cls for cls in _CONCRETE_FUSE_MODELS if cls.model_config.get("extra") == "forbid"
)
_SAFE_IDENT_STRAT = st.from_regex(r"ident_[a-z0-9_]{1,10}", fullmatch=True)

_MACRO_STEP_PARAMS: dict[str, dict[str, Any]] = {
    "phone_e164": {"country": "US"},
    "phone": {"country": "US"},
    "phone_standardize": {"country": "US"},
    "e164": {"country": "US"},
    "synonym_replace": {"mapping": {"corp": "corporation"}},
    "synonyms": {"mapping": {"corp": "corporation"}},
    "replace_synonyms": {"mapping": {"corp": "corporation"}},
    "regex_replace": {"pattern": "[0-9]+", "replacement": "#", "flags": "g"},
    "replace_regex": {"pattern": "[0-9]+", "replacement": "#", "flags": "g"},
    "regex_sub": {"pattern": "[0-9]+", "replacement": "#", "flags": "g"},
    "regex_extract": {"pattern": "([a-z]+)", "group": 1},
    "extract_regex": {"pattern": "([a-z]+)", "group": 1},
    "null_if": {"values": ["N/A", ""]},
    "null_junk": {"values": ["N/A", ""]},
    "substring": {"start": 1, "length": 4},
    "substr": {"start": 1, "length": 4},
    "first_n": {"start": 1, "length": 4},
    "custom_sql": {"sql_expression": "COALESCE({col}, '')"},
}


def _annotation_has_excluded_fields(ann: Any, visited: set[type[Any]]) -> bool:
    if isinstance(ann, type) and issubclass(ann, FuseBaseModel):
        return _has_excluded_fields(ann, visited)
    return any(_annotation_has_excluded_fields(arg, visited) for arg in get_args(ann))


def _has_excluded_fields(cls: type[FuseBaseModel], seen: set[type[Any]] | None = None) -> bool:
    visited = set[type[Any]]() if seen is None else seen
    if cls in visited:
        return False
    visited.add(cls)
    return any(
        finfo.exclude or _annotation_has_excluded_fields(finfo.annotation, visited)
        for finfo in cls.model_fields.values()
    )


_ROUNDTRIP_EXACT_MODELS: frozenset[type[FuseBaseModel]] = frozenset(
    cls for cls in _CONCRETE_FUSE_MODELS if not _has_excluded_fields(cls)
)


# ---------------------------------------------------------------------------
# 1. FuseBaseModel contract invariants
# ---------------------------------------------------------------------------


@given(cls=st.sampled_from(_CONCRETE_FUSE_MODELS), data=st.data())
@_PROP_SETTINGS
def test_fuse_base_model_json_roundtrip(cls: type[FuseBaseModel], data: st.DataObject) -> None:
    """Sampled FuseBaseModel instances round-trip cleanly through JSON serialization."""
    instance = data.draw(st.from_type(cls))
    dumped_json = instance.model_dump_json()
    revalidated = cls.model_validate_json(dumped_json)
    assert revalidated.model_dump() == instance.model_dump()
    if cls in _ROUNDTRIP_EXACT_MODELS:
        assert revalidated == instance


@given(cls=st.sampled_from(_EXTRA_FORBID_MODELS), data=st.data(), extra_suffix=st.text(min_size=1, max_size=10))
@_PROP_SETTINGS
def test_fuse_base_model_extra_forbid_rejects_unknown_keys(
    cls: type[FuseBaseModel], data: st.DataObject, extra_suffix: str
) -> None:
    """Models configured with extra='forbid' reject any unexpected key."""
    instance = data.draw(st.from_type(cls))
    payload = instance.model_dump()
    payload[f"__fuse_unexpected_{extra_suffix}"] = "unexpected"
    with pytest.raises(ValidationError):
        cls.model_validate(payload)


@given(bad_float=st.sampled_from([float("nan"), float("inf"), float("-inf")]))
@example(bad_float=float("nan"))
@_PROP_SETTINGS
def test_fuse_base_model_allow_inf_nan_false_rejects_nonfinite(bad_float: float) -> None:
    """FuseBaseModel rejects NaN and +/-Inf via allow_inf_nan=False."""
    assert FuseBaseModel.model_config.get("allow_inf_nan") is False
    with pytest.raises(ValidationError):
        HistogramBucket(bucket_index=0, count=1, percentage=bad_float)


# ---------------------------------------------------------------------------
# 2. Grammar-based sqlglot AST fuzzing for SQL security validators
# ---------------------------------------------------------------------------


@st.composite
def _safe_where_predicate_ast(draw: st.DrawFn) -> exp.Expression:
    col_a = exp.column(draw(_SAFE_IDENT_STRAT), quoted=draw(st.booleans()))
    lit_num = exp.Literal.number(draw(st.integers(min_value=-100, max_value=100)))
    lit_str = exp.Literal.string(draw(st.from_regex(r"[a-zA-Z0-9_ ]{0,10}", fullmatch=True)))
    leaf_kind = draw(st.sampled_from(["eq_num", "gt_num", "eq_str", "is_null"]))
    if leaf_kind == "eq_num":
        pred: exp.Expression = exp.EQ(this=col_a, expression=lit_num)
    elif leaf_kind == "gt_num":
        pred = exp.GT(this=col_a, expression=lit_num)
    elif leaf_kind == "eq_str":
        pred = exp.EQ(this=col_a, expression=lit_str)
    else:
        pred = exp.Is(this=col_a, expression=exp.Null())
    if draw(st.booleans()):
        col_b = exp.column(draw(_SAFE_IDENT_STRAT))
        rhs = exp.LTE(this=col_b, expression=exp.Literal.number(50))
        pred = exp.And(this=pred, expression=rhs) if draw(st.booleans()) else exp.Or(this=pred, expression=rhs)
    return pred


@st.composite
def _safe_readonly_select_ast(draw: st.DrawFn) -> exp.Expression:
    tbl = exp.table_(draw(_SAFE_IDENT_STRAT), quoted=draw(st.booleans()))
    cols = [exp.column(c) for c in draw(st.lists(_SAFE_IDENT_STRAT, min_size=1, max_size=3, unique=True))]
    query: exp.Select = exp.select(*cols).from_(tbl)
    if draw(st.booleans()):
        query = query.where(draw(_safe_where_predicate_ast()))
    if draw(st.booleans()):
        query = query.limit(draw(st.integers(min_value=1, max_value=100)))
    return query


@st.composite
def _hostile_sql_ast(draw: st.DrawFn) -> str:
    tbl_name = draw(_SAFE_IDENT_STRAT)
    tbl_expr = exp.table_(tbl_name, quoted=True)
    q_tbl = escape_identifier(tbl_name)
    file_fn = draw(
        st.sampled_from(
            ["read_parquet", "read_csv_auto", "read_xlsx", "read_json", "sqlite_scan", "getenv", "duckdb_secrets"]
        )
    )
    ext = draw(st.sampled_from(["parquet", "csv", "jsonl", "xlsx", "ddb", "csv.gz"]))
    kind = draw(
        st.sampled_from(
            [
                "drop",
                "delete",
                "insert",
                "update",
                "create",
                "alter",
                "copy",
                "pragma",
                "attach",
                "file_func",
                "file_table",
                "multi",
            ]
        )
    )
    builders: dict[str, str] = {
        "drop": exp.Drop(this=tbl_expr, kind="TABLE").sql("duckdb"),
        "delete": exp.delete(tbl_expr).sql("duckdb"),
        "insert": exp.insert(
            exp.Values(expressions=[exp.Tuple(expressions=[exp.Literal.number(1)])]), into=tbl_expr
        ).sql("duckdb"),
        "update": exp.update(tbl_expr, {q_tbl: exp.Literal.number(1)}).sql("duckdb"),
        "create": exp.Create(this=tbl_expr, kind="TABLE", expression=exp.select("1")).sql("duckdb"),
        "alter": f"ALTER TABLE {q_tbl} DROP COLUMN x",
        "copy": f"COPY {q_tbl} TO 'out.{ext}'",
        "pragma": "PRAGMA memory_limit='1G'",
        "attach": f"ATTACH 'other.{ext}' AS ext_db",
        "file_func": exp.select("*")
        .from_(exp.Anonymous(this=file_fn, expressions=[exp.Literal.string(f"x.{ext}")]))
        .sql("duckdb"),
        "file_table": exp.select("*").from_(exp.Table(this=exp.Literal.string(f"secret.{ext}"))).sql("duckdb"),
        "multi": f"SELECT 1 FROM {q_tbl}; DROP TABLE {q_tbl}",
    }
    return builders[kind]


@given(select_ast=_safe_readonly_select_ast(), where_ast=_safe_where_predicate_ast())
@_PROP_SETTINGS
def test_sqlglot_grammar_safe_asts_accepted_by_readonly_and_where_validators(
    select_ast: exp.Expression, where_ast: exp.Expression
) -> None:
    """Grammar-generated safe SELECT and scalar WHERE ASTs always pass read-only validation."""
    parsed = validate_read_only_sql(select_ast.sql("duckdb"))
    assert isinstance(parsed, exp.Expression)
    validate_where_clause(where_ast.sql("duckdb"))


@given(hostile_sql=_hostile_sql_ast())
@example(hostile_sql="SELECT * FROM read_parquet('secret.parquet')")
@example(hostile_sql="DROP TABLE users")
@example(hostile_sql='DELETE FROM "on"')
@_PROP_SETTINGS
def test_sqlglot_grammar_hostile_asts_rejected_across_all_sql_validators(hostile_sql: str) -> None:
    """DDL, DML, pragma, attach, replacement-scan, and file-reading ASTs are rejected by all SQL validators."""
    with pytest.raises(ReadOnlySQLViolationError, match=r".+"):
        validate_read_only_sql(hostile_sql)
    with pytest.raises(ReadOnlySQLViolationError, match=r".+"):
        validate_where_clause(hostile_sql)
    with pytest.raises(ValueError, match=r".+"):
        validate_blocking_sql(hostile_sql)


@given(raw_sql=st.text(alphabet=st.characters(blacklist_categories=["Cs"]), max_size=80))
@example(raw_sql="SELECT $tag$unclosed")
@example(raw_sql="/* comment */ ; --")
@_PROP_SETTINGS
def test_sql_validators_never_raise_unhandled_exceptions_on_arbitrary_fuzz_strings(raw_sql: str) -> None:
    """validate_read_only_sql, validate_where_clause, and validate_blocking_sql never leak unhandled parser exceptions."""
    with suppress(ReadOnlySQLViolationError):
        validate_read_only_sql(raw_sql)
    with suppress(ReadOnlySQLViolationError):
        validate_where_clause(raw_sql)
    with suppress(ValueError):
        validate_blocking_sql(raw_sql)


# ---------------------------------------------------------------------------
# 3. Golden sqlglot AST assertions across macros and comparison templates
# ---------------------------------------------------------------------------


def _assert_no_nonspillable_ast_ops(stmt: exp.Expression) -> None:
    assert stmt.find(exp.AggFunc, exp.Pivot, exp.SortArray, exp.ArrayFilter, exp.Transform) is None
    for fn in stmt.find_all(exp.Func):
        fn_name = (fn.name if isinstance(fn, exp.Anonymous) else fn.sql_name()).lower()
        assert not any(bad in fn_name for bad in NON_SPILLABLE_FUNCS), (
            f"Non-spillable op leaked outside @distinct_values: {fn_name}"
        )


def test_golden_sqlglot_ast_all_builtin_normalization_macros() -> None:
    """Every built-in macro step and alias quotes identifiers, parses as DuckDB AST, and keeps non-spillable ops inside @distinct_values."""
    adv_src = 'src "odd"'
    adv_in = 'raw "col"'
    adv_out = 'out "col"'
    all_step_names = sorted({*STEP_REGISTRY, *STEP_ALIASES})
    for idx, step_name in enumerate(all_step_names):
        params = _MACRO_STEP_PARAMS.get(step_name, {})
        macro = MacroDefinition(
            id=f"m_{idx}",
            name=f"M {step_name}",
            input_column=adv_in,
            output_column=adv_out,
            steps=[MacroStep(type=step_name, params=params)],
        )
        mat_sql = MacroCompiler.compile_table_materialization_sql(
            adv_src, [macro], ["__row", adv_in], distinct_ratios={adv_in: 0.9}
        )
        stmts = [s for s in sqlglot.parse(mat_sql, read="duckdb") if s is not None]
        create_main = [s for s in stmts if isinstance(s, exp.Create) and not s.args.get("properties")]
        assert len(create_main) == 1
        main_select = create_main[0].expression
        assert isinstance(main_select, exp.Select)
        assert not any(isinstance(e, exp.Star) for e in main_select.expressions)
        _assert_no_nonspillable_ast_ops(main_select)
        quoted_names = {ident.this for ident in create_main[0].find_all(exp.Identifier) if ident.args.get("quoted")}
        assert f"norm_{adv_src}" in quoted_names
        assert adv_out in quoted_names


def test_golden_sqlglot_ast_builtin_comparison_templates_and_sentinel_hoisting() -> None:
    """Built-in comparison templates and multi-threshold fuzzy comparators have valid DuckDB ASTs, zero l./r. aliases, and -100 sentinel hoisting."""
    for tmpl in list_builtin_templates():
        for comp in tmpl.comparisons:
            assert comp.comparison_levels[0].is_null_level is True
            assert comp.comparison_levels[-1].sql_condition == "ELSE"
            for lvl in comp.comparison_levels[:-1]:
                parsed = sqlglot.parse_one(lvl.sql_condition, read="duckdb")
                assert not any((col.table or "").lower() in ("l", "r") for col in parsed.find_all(exp.Column))

    for ctype, kw_name, thr in (
        ("LevenshteinAtThresholds", "distance_thresholds", [1, 2]),
        ("DamerauLevenshteinAtThresholds", "distance_thresholds", [1, 2]),
        ("JaroWinklerAtThresholds", "score_thresholds", [0.92, 0.85]),
        ("JaroAtThresholds", "score_thresholds", [0.9, 0.8]),
        ("JaccardAtThresholds", "score_thresholds", [0.85, 0.7]),
    ):
        built_cmp: Any = build_splink_comparison(ctype, "weird col", **{kw_name: thr}).get_comparison("duckdb")
        comp_dict: dict[str, Any] = built_cmp.as_dict()
        null_lvl = comp_dict["comparison_levels"][0]
        assert null_lvl["is_null_level"] is True
        null_ast = sqlglot.parse_one(str(null_lvl["sql_condition"]), read="duckdb")
        eq_nodes = list(null_ast.find_all(exp.EQ))
        if ctype == "JaccardAtThresholds":
            assert not any(isinstance(eq.expression, exp.Neg) and eq.expression.this.name == "100" for eq in eq_nodes)
            assert any(isinstance(eq.expression, exp.Literal) and eq.expression.this == "0" for eq in eq_nodes)
        else:
            assert any(isinstance(eq.expression, exp.Neg) and eq.expression.this.name == "100" for eq in eq_nodes)
        ident_map = {ident.this: bool(ident.args.get("quoted")) for ident in null_ast.find_all(exp.Identifier)}
        assert ident_map.get("weird col_l") is True
        assert ident_map.get("weird col_r") is True
        for lvl in comp_dict["comparison_levels"]:
            cond = str(lvl.get("sql_condition") or "")
            if cond.strip().upper() != "ELSE":
                lvl_ast = sqlglot.parse_one(cond, read="duckdb")
                assert not any((c.table or "").lower() in ("l", "r") for c in lvl_ast.find_all(exp.Column))


# ---------------------------------------------------------------------------
# 4. MacroCompiler, blocking SQL, sentinel, and clamping property invariants
# ---------------------------------------------------------------------------


@given(
    op_name=st.sampled_from(sorted(DISTINCT_EVAL_OPS)),
    ratio=st.floats(min_value=0.25, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@example(op_name="double_metaphone", ratio=0.95)
@_PROP_SETTINGS
def test_macro_compiler_distinct_eval_ops_always_route_via_distinct_values(op_name: str, ratio: float) -> None:
    """Heavy/non-spillable ops in DISTINCT_EVAL_OPS always push down via @distinct_values regardless of ratio."""
    params = _MACRO_STEP_PARAMS.get(op_name, {})
    macro = MacroDefinition(
        id=f"m_{op_name}",
        name=f"Macro {op_name}",
        input_column="col",
        output_column="col_norm",
        steps=[MacroStep(type=op_name, params=params)],
    )
    sql = MacroCompiler.compile_table_materialization_sql(
        "src", [macro], ["__row", "col"], distinct_ratios={"col": ratio}
    )
    assert "SELECT DISTINCT" in sql
    assert "__dict_" in sql


@given(
    op_name=st.sampled_from(["lower", "upper", "trim", "strip_accents"]),
    low_ratio=st.floats(min_value=0.0, max_value=0.249, allow_nan=False, allow_infinity=False),
    high_ratio=st.floats(min_value=0.25, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@example(op_name="lower", low_ratio=0.1, high_ratio=0.5)
@_PROP_SETTINGS
def test_macro_compiler_cardinality_threshold_routing(op_name: str, low_ratio: float, high_ratio: float) -> None:
    """Simple ops route via @distinct_values iff distinct ratio < 0.25."""
    macro = MacroDefinition(
        id=f"m_{op_name}",
        name=f"Macro {op_name}",
        input_column="col",
        output_column="col_norm",
        steps=[MacroStep(type=op_name)],
    )
    low_sql = MacroCompiler.compile_table_materialization_sql(
        "src", [macro], ["__row", "col"], distinct_ratios={"col": low_ratio}
    )
    high_sql = MacroCompiler.compile_table_materialization_sql(
        "src", [macro], ["__row", "col"], distinct_ratios={"col": high_ratio}
    )
    assert "SELECT DISTINCT" in low_sql
    assert "__dict_" in low_sql
    assert "__dict_" not in high_sql


@given(perm=st.permutations([0, 1, 2, 3]))
@example(perm=[3, 2, 1, 0])
@_PROP_SETTINGS
def test_sort_macros_topologically_preserves_dag_order_and_is_idempotent(perm: list[int]) -> None:
    """Topological macro sorting deterministically recovers DAG order, puts producers before in-place steps, and is idempotent."""
    chain_macros = [
        MacroDefinition(
            id="m_c1", name="C1", input_column="raw_name", output_column="c1", steps=[MacroStep(type="lower")]
        ),
        MacroDefinition(id="m_c2", name="C2", input_column="c1", output_column="c2", steps=[MacroStep(type="trim")]),
        MacroDefinition(id="m_c3", name="C3", input_column="c2", output_column="c3", steps=[MacroStep(type="upper")]),
        MacroDefinition(id="m_c4", name="C4", input_column="c3", output_column="c4", steps=[MacroStep(type="soundex")]),
    ]
    shuffled_chain = [chain_macros[idx] for idx in perm]
    inplace_pair = [
        MacroDefinition(
            id="m_in", name="Inplace", input_column="clean", output_column="clean", steps=[MacroStep(type="upper")]
        ),
        MacroDefinition(
            id="m_prod", name="Producer", input_column="raw_name", output_column="clean", steps=[MacroStep(type="trim")]
        ),
    ]
    ordered_chain = MacroCompiler.sort_macros_topologically(shuffled_chain)
    ordered_inplace = MacroCompiler.sort_macros_topologically(inplace_pair)
    assert [m.id for m in ordered_chain] == ["m_c1", "m_c2", "m_c3", "m_c4"]
    assert [m.id for m in MacroCompiler.sort_macros_topologically(ordered_chain)] == ["m_c1", "m_c2", "m_c3", "m_c4"]
    assert [m.id for m in ordered_inplace] == ["m_prod", "m_in"]


@given(
    step_type=st.sampled_from(
        [
            "lower",
            "upper",
            "trim",
            "collapse_whitespace",
            "title",
            "soundex",
            "strip_accents",
            "nfkc",
            "token_sort",
            "email_rfc5321",
            "null_if",
            "date_iso",
        ]
    ),
    sample_text=st.none() | st.text(alphabet=st.characters(blacklist_characters="\x00"), max_size=32),
)
@example(step_type="null_if", sample_text="O'Connor")
@_PROP_SETTINGS
def test_macro_compiler_arbitrary_unicode_and_null_compiles_parseable_duckdb_sql(
    step_type: str, sample_text: str | None
) -> None:
    """Compiling arbitrary Unicode and NULL inputs produces valid DuckDB SQL ASTs."""
    params: dict[str, Any] = {"values": [sample_text]} if step_type == "null_if" and sample_text is not None else {}
    expr_sql, _ = MacroCompiler._compile_step(step_type, escape_literal(sample_text), params)
    parsed = sqlglot.parse_one(expr_sql, read="duckdb")
    assert isinstance(parsed, exp.Expression)


@given(cols=st.lists(_SAFE_IDENT_STRAT, min_size=1, max_size=4, unique=True))
@example(cols=["first_name", "surname"])
@_PROP_SETTINGS
def test_validate_blocking_sql_top_level_or_split_preserves_conjunct_count(cols: list[str]) -> None:
    """Top-level OR auto-splitting preserves exact branch count and each branch validates."""
    combined_sql = " OR ".join(f"l.{escape_identifier(col)} = r.{escape_identifier(col)}" for col in cols)
    split_branches = split_top_level_or_rules(combined_sql)
    assert len(split_branches) == len(cols)
    for branch in split_branches:
        assert validate_blocking_sql(branch)


@given(
    col_l=_SAFE_IDENT_STRAT,
    col_r=_SAFE_IDENT_STRAT,
    mode=st.sampled_from(["gt", "lt", "gte", "lte", "neq", "same_l", "same_r"]),
)
@example(col_l="age", col_r="age", mode="gt")
@_PROP_SETTINGS
def test_validate_blocking_sql_rejects_rules_without_lr_equi_anchor(col_l: str, col_r: str, mode: str) -> None:
    """Blocking rules lacking an l/r equality anchor always raise ValueError."""
    ql = escape_identifier(col_l)
    qr = escape_identifier(col_r)
    op_map = {"gt": ">", "lt": "<", "gte": ">=", "lte": "<=", "neq": "!="}
    if mode in op_map:
        bad_sql = f"l.{ql} {op_map[mode]} r.{qr}"
    elif mode == "same_l":
        bad_sql = f"l.{ql} = l.{qr}"
    else:
        bad_sql = f"r.{ql} = r.{qr}"
    with pytest.raises(ValueError, match="BLOCKING_NO_EQUI_JOIN"):
        validate_blocking_sql(bad_sql)


@st.composite
def _multi_threshold_string_cmp(draw: st.DrawFn) -> tuple[str, str, list[int] | list[float]]:
    kind = draw(st.sampled_from(["levenshtein", "dameraulevenshtein", "jarowinkler", "jaro", "jaccard"]))
    if kind in ("levenshtein", "dameraulevenshtein"):
        dists = sorted(draw(st.lists(st.integers(min_value=1, max_value=8), min_size=2, max_size=3, unique=True)))
        return kind, "distance_thresholds", dists
    scores = sorted(
        draw(
            st.lists(
                st.floats(min_value=0.5, max_value=0.95, allow_nan=False, allow_infinity=False),
                min_size=2,
                max_size=3,
                unique=True,
            )
        ),
        reverse=True,
    )
    return kind, "score_thresholds", scores


@given(spec=_multi_threshold_string_cmp(), col_name=_SAFE_IDENT_STRAT)
@example(spec=("levenshtein", "distance_thresholds", [1, 2]), col_name="surname")
@_PROP_SETTINGS
def test_sentinel_hoisted_comparisons_emit_suffix_null_level_without_lr_aliases(
    spec: tuple[str, str, list[int] | list[float]], col_name: str
) -> None:
    """Multi-threshold string comparisons emit _l/_r null levels and never leak l./r. aliases."""
    ctype, kw_arg, thresholds = spec
    comp_obj: Any = build_splink_comparison(ctype, col_name, **{kw_arg: thresholds}).get_comparison("duckdb")
    comp_dict: dict[str, Any] = comp_obj.as_dict()
    levels: list[dict[str, Any]] = comp_dict["comparison_levels"]
    null_level = levels[0]
    assert null_level.get("is_null_level") is True
    if ctype == "jaccard":
        assert "-100" not in null_level["sql_condition"]
        assert "length(" in null_level["sql_condition"].lower()
    else:
        assert "-100" in null_level["sql_condition"]
    assert f'"{col_name}_l"' in null_level["sql_condition"]
    assert f'"{col_name}_r"' in null_level["sql_condition"]
    for lvl in levels:
        sql_cond = str(lvl.get("sql_condition") or "")
        if sql_cond.strip().upper() == "ELSE":
            continue
        ast = sqlglot.parse_one(sql_cond, read="duckdb")
        assert not any((col.table or "").lower() in ("l", "r") for col in ast.find_all(exp.Column))


_LINKER_PROB_STRAT = st.one_of(
    st.floats(min_value=1e-12, max_value=1.0 - 1e-12, allow_nan=False, allow_infinity=False),
    st.sampled_from([1e-12, 1e-10, 1e-8, 1e-6, 0.5, 1.0 - 1e-6, 1.0 - 1e-8, 1.0 - 1e-10, 1.0 - 1e-12]),
)


@given(
    m_val=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    u_val=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    prior_val=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@example(m_val=0.0, u_val=1.0, prior_val=0.0)
@example(m_val=-10.0, u_val=10.0, prior_val=-1.0)
@_PROP_SETTINGS
def test_probability_clamping_strict_bounds(m_val: float, u_val: float, prior_val: float) -> None:
    """Settings-dict probability clamping enforces [1e-6, 1-1e-6] and [1e-9, 1-1e-9] on wide inputs."""
    settings_dict: dict[str, Any] = {
        "probability_two_random_records_match": prior_val,
        "comparisons": [
            {
                "output_column_name": "name",
                "comparison_levels": [
                    {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"name_l" = "name_r"', "m_probability": m_val, "u_probability": u_val},
                    {"sql_condition": "ELSE", "m_probability": m_val, "u_probability": u_val},
                ],
            }
        ],
    }
    clamped_dict = _clamp_settings_probabilities(settings_dict)
    exp_m = max(1e-6, min(1.0 - 1e-6, m_val))
    exp_u = max(1e-6, min(1.0 - 1e-6, u_val))
    exp_prior = max(1e-9, min(1.0 - 1e-9, prior_val))
    assert clamped_dict["probability_two_random_records_match"] == exp_prior
    for lvl in clamped_dict["comparisons"][0]["comparison_levels"][1:]:
        assert lvl["m_probability"] == exp_m
        assert lvl["u_probability"] == exp_u


@given(
    m1=_LINKER_PROB_STRAT,
    m2=_LINKER_PROB_STRAT,
    u1=_LINKER_PROB_STRAT,
    u2=_LINKER_PROB_STRAT,
    prior_val=_LINKER_PROB_STRAT,
)
@example(m1=1e-12, m2=1e-12, u1=1.0 - 1e-12, u2=1.0 - 1e-12, prior_val=1e-12)
@example(m1=1e-12, m2=1.0 - 1e-12, u1=0.9, u2=0.9, prior_val=1.0 - 1e-12)
@example(m1=0.2, m2=0.2, u1=0.8, u2=0.8, prior_val=0.01)
@_PROP_SETTINGS
def test_clamp_linker_probabilities_bounded_simplex(
    m1: float, m2: float, u1: float, u2: float, prior_val: float
) -> None:
    """Linker clamping projects non-null m/u vectors onto the [1e-6, 1-1e-6] unit simplex on every draw."""
    import splink
    import splink.comparison_library as cl

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE prop_clamp_t (unique_id INT, name VARCHAR); INSERT INTO prop_clamp_t VALUES (1, 'Ada'), (2, 'Bob');"
        )
        comp = cl.ExactMatch("name").get_comparison("duckdb").as_dict()  # type: ignore[no-untyped-call]
        comp["comparison_levels"][1]["m_probability"] = m1
        comp["comparison_levels"][2]["m_probability"] = m2
        comp["comparison_levels"][1]["u_probability"] = u1
        comp["comparison_levels"][2]["u_probability"] = u2
        db_api = splink.DuckDBAPI(connection=con)
        sdf = db_api.register(con.table("prop_clamp_t"), table_name="prop_clamp_reg")
        sc = splink.SettingsCreator.from_path_or_dict(
            {"link_type": "dedupe_only", "probability_two_random_records_match": prior_val, "comparisons": [comp]}
        )
        lnk = clamp_linker_probabilities(splink.Linker(sdf, settings=sc, validate_settings=False))
        out_d = lnk.misc.save_model_to_json()
        exp_prior = max(1e-9, min(1.0 - 1e-9, prior_val))
        assert out_d["probability_two_random_records_match"] == pytest.approx(exp_prior)
        assert 1e-9 <= out_d["probability_two_random_records_match"] <= 1.0 - 1e-9
        nn = out_d["comparisons"][0]["comparison_levels"][1:]
        ms = [float(lv["m_probability"]) for lv in nn]
        us = [float(lv["u_probability"]) for lv in nn]
        assert all(1e-6 <= p <= 1.0 - 1e-6 for p in (*ms, *us))
        assert sum(ms) == pytest.approx(1.0, abs=1e-9)
        assert sum(us) == pytest.approx(1.0, abs=1e-9)
        if m1 > m2:
            assert ms[0] >= ms[1]
        elif m2 > m1:
            assert ms[1] >= ms[0]
        if u1 > u2:
            assert us[0] >= us[1]
        elif u2 > u1:
            assert us[1] >= us[0]
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 5. SQL identifier, canonical pair ordering, scalar coercion & config
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def prop_duckdb_con() -> Iterator[duckdb.DuckDBPyConnection]:
    """Provide a module-scoped in-memory DuckDB connection with a canary table."""
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE _canary (id INT)")
    con.execute("INSERT INTO _canary VALUES (42)")
    try:
        yield con
    finally:
        con.close()


@pytest.fixture(scope="module")
def prop_sqlite_engine() -> Iterator[Any]:
    """Provide a module-scoped initialized in-memory SQLite engine."""
    engine = create_sqlite_engine(":memory:")
    init_db(engine)
    with Session(engine) as session:
        session.add_all(
            [
                LabelSet(id="ls_ab", name="ls_ab", kind="human"),
                LabelSet(id="ls_ba", name="ls_ba", kind="human"),
                LabelSet(id="ls_id", name="ls_id", kind="human"),
            ]
        )
        session.commit()
    try:
        yield engine
    finally:
        engine.dispose()


@given(
    raw_ident=st.text(
        alphabet=st.characters(blacklist_characters="\x00", blacklist_categories=["Cs"]), min_size=1, max_size=32
    ).filter(lambda s: bool(unquote_identifier(s.strip())))
)
@example(raw_ident='weird "col"; DROP TABLE _canary')
@_PROP_SETTINGS
def test_escape_identifier_roundtrips_through_duckdb_without_injection(
    prop_duckdb_con: duckdb.DuckDBPyConnection, raw_ident: str
) -> None:
    """escape_identifier safely quotes arbitrary identifiers with quotes/semicolons in DuckDB."""
    expected_name = unquote_identifier(raw_ident.strip())
    escaped = escape_identifier(raw_ident)
    cursor = prop_duckdb_con.execute(f"SELECT 1 AS {escaped}")
    row = cursor.fetchone()
    col_name = cursor.description[0][0] if cursor.description else ""
    canary = prop_duckdb_con.execute("SELECT id FROM _canary").fetchone()
    assert row == (1,)
    assert col_name == expected_name
    assert canary == (42,)


@given(
    src_a=st.text(min_size=1, max_size=12),
    uid_a=st.text(min_size=1, max_size=12),
    src_b=st.text(min_size=1, max_size=12),
    uid_b=st.text(min_size=1, max_size=12),
)
@example(src_a="b", uid_a="20", src_b="a", uid_b="10")
@_PROP_SETTINGS
def test_canonical_pair_ordering_symmetry_and_idempotency(
    prop_sqlite_engine: Any, src_a: str, uid_a: str, src_b: str, uid_b: str
) -> None:
    """labels_current canonicalizes (l, r) pairs symmetrically and idempotently."""
    tag = uuid4().hex[:12]
    with Session(prop_sqlite_engine) as session:
        session.add(
            Label(
                id=f"l1_{tag}",
                label_set_id="ls_ab",
                uid_l=uid_a,
                src_l=src_a,
                uid_r=uid_b,
                src_r=src_b,
                clerical_match_score=1.0,
                reviewer="tester",
                queue_source="manual",
            )
        )
        session.add(
            Label(
                id=f"l2_{tag}",
                label_set_id="ls_ba",
                uid_l=uid_b,
                src_l=src_b,
                uid_r=uid_a,
                src_r=src_a,
                clerical_match_score=1.0,
                reviewer="tester",
                queue_source="manual",
            )
        )
        session.flush()
        row_ab = session.execute(
            text("SELECT uid_l, src_l, uid_r, src_r FROM labels_current WHERE label_set_id = 'ls_ab'")
        ).one()
        row_ba = session.execute(
            text("SELECT uid_l, src_l, uid_r, src_r FROM labels_current WHERE label_set_id = 'ls_ba'")
        ).one()
        session.add(
            Label(
                id=f"l3_{tag}",
                label_set_id="ls_id",
                uid_l=row_ab[0],
                src_l=row_ab[1],
                uid_r=row_ab[2],
                src_r=row_ab[3],
                clerical_match_score=1.0,
                reviewer="tester",
                queue_source="manual",
            )
        )
        session.flush()
        row_id = session.execute(
            text("SELECT uid_l, src_l, uid_r, src_r FROM labels_current WHERE label_set_id = 'ls_id'")
        ).one()
        assert tuple(row_ab) == tuple(row_ba)
        assert tuple(row_id) == tuple(row_ab)
        assert (row_ab[1], row_ab[0]) <= (row_ab[3], row_ab[2])
        session.rollback()
