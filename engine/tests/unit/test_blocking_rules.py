"""Unit tests for P-11 sqlglot blocking AST validation, OR auto-split, array disjunctions, and blocking routes."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import duckdb
import pytest
import splink.blocking_rule_library as brl
import splink.comparison_library as cl
import sqlglot
from fastapi import HTTPException
from splink.blocking_rule_library import CustomRule
from sqlalchemy import select

import fused_engine.blocking.rules as rules_mod
from fused_engine.api.routers.blocking import (
    analyse_blocking_rules,
    estimate_suggestion_pairs,
    get_blocking_suggestions,
    skew_cache_key,
    validate_rules_or_400,
)
from fused_engine.blocking import (
    blocking_cache_prefix,
    count_comparisons,
    detect_block_skew,
    expand_blocking_rule,
    extract_rule_sql,
    filter_branch_arrays,
    filter_rules_for_tables,
    is_id_like_column,
    normalize_sql_ast,
    split_top_level_or_rules,
    validate_blocking_sql,
)
from fused_engine.schemas import BlockingAnalysisRequest, BlockingRule
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.settings import compile_settings_dict, create_custom_blocking_rule
from fused_engine.sqlutil import register_sql_macros
from fused_engine.storage.models import BlockingCache
from fused_engine.storage.store import ProjectStore, register_phonetic_udfs

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient

_HOSTILE_BLOCKING_SQL = (
    "",
    "   \t\n",
    "-- injected",
    "col_l = col_r -- inline",
    "/* block */ col_l = col_r",
    "col_l = col_r; DROP TABLE users;",
    "DROP TABLE users",
    "INSERT INTO users VALUES (1)",
    "col_l IN (SELECT id FROM t)",
    "EXISTS (SELECT 1 FROM t WHERE t.id = l.id)",
    "array_agg(l.col) = array_agg(r.col)",
    "list(l.col) = list(r.col)",
    "string_agg(l.col, ',') = string_agg(r.col, ',')",
    "count(l.id) = count(r.id)",
    "l.a > r.a",
    "l.k = 'CONST'",
    "NOT (l.a = r.a)",
    "(l.a = r.a) = FALSE",
    "(l.a = r.a) IS FALSE",
    "(l.a = r.a OR l.b > r.b) AND l.c > r.c",
    "len(list_intersect(l.tags, r.tags)) = 0",
    "len(list_intersect(l.tags, r.tags)) < 1",
    "len(list_intersect(l.tags, r.tags)) >= 2",
    "NOT array_has_any(l.tags, r.tags)",
    "array_intersect(l.tags, r.tags)",
    "list_intersect(l.tags, r.tags)",
    "array_has_any(l.tags || r.tags, ['vip'])",
    "list_has_any(l.tags || r.tags, ['vip'])",
    "len(list_intersect(l.tags || r.tags, ['vip'])) > 0",
    "array_length(array_intersect(l.tags || r.tags, r.tags)) >= 1",
    "array_has_any(l.tags, r.tags, ['vip'])",
    "l.city = r.city AND (list_intersect(l.tags, r.tags))",
    "l.a = r.a AND \"read_csv\"('secret.csv') IS NOT NULL",
    "l.a = r.a AND row_number() OVER () = 1",
    r"l.a = r.a AND l.b = E'\\'",
    '"_l" = "_r"',
    "_l = _r",
    '"  _l" = "  _r"',
)


@pytest.mark.parametrize("bad_sql", _HOSTILE_BLOCKING_SQL)
def test_validate_blocking_sql_rejects_non_equijoin_and_hostile_sql(bad_sql: str) -> None:
    """Verify P-11 AST validation rejects missing equi-join anchors, bare _l/_r identifiers, comments, DDL/DML, and subqueries."""
    with pytest.raises(ValueError, match=r".+"):
        validate_blocking_sql(bad_sql)


@pytest.mark.parametrize("bare_lr", ['"_l" = "_r"', "_l = _r", '"  _l" = "  _r"'])
def test_bare_lr_suffix_rejected_with_blocking_no_equi_join(bare_lr: str) -> None:
    """Verify T4-06 rejects bare _l/_r column tokens with BLOCKING_NO_EQUI_JOIN rather than synthesizing empty identifiers."""
    with pytest.raises(ValueError, match="BLOCKING_NO_EQUI_JOIN"):
        validate_blocking_sql(bare_lr)


@pytest.mark.parametrize(
    "good_sql",
    [
        "l.a = r.a",
        "l.a IS NOT DISTINCT FROM r.a",
        "(l.a = r.a OR l.b = r.b) AND l.c > r.c",
        "list_has_any(l.tags, r.tags)",
        "len(list_intersect(l.tags, r.tags)) > 0",
        "array_length(array_intersect(l.tags, r.tags)) >= 1",
        "0 < len(list_intersect(l.tags, r.tags))",
        "l.city = r.city AND len(list_intersect(l.tags, r.tags)) = 0",
        "l.city = r.city AND NOT array_has_any(l.tags, r.tags)",
        "l.city = r.city AND len(list_intersect(l.tags, r.tags)) >= 2",
    ],
)
def test_validate_blocking_sql_accepts_valid_equijoin_and_array_predicates(good_sql: str) -> None:
    """Verify P-11 AST validation accepts anchored disjunctions and positive array intersection predicates."""
    assert validate_blocking_sql(good_sql)


def test_validate_blocking_sql_none_ast_raises_value_error() -> None:
    """Verify validate_blocking_sql raises ValueError when normalize_lr_suffix_ast returns None instead of crashing with AttributeError."""
    with (
        patch("fused_engine.sqlutil.normalize_lr_suffix_ast", return_value=None),
        pytest.raises(ValueError, match="Invalid SQL in blocking rule"),
    ):
        validate_blocking_sql("l.col = r.col")


def test_normalize_sql_ast_and_is_id_like_column_helpers() -> None:
    """Verify PA2-A4-02 normalize_sql_ast and PA2-A4-03 is_id_like_column public helpers."""
    ast = normalize_sql_ast("first_name_l = first_name_r AND tag_l = 'X'", {"tag_l"})
    assert ast is not None
    rendered = str(ast.sql("duckdb"))
    assert "l.first_name = r.first_name" in rendered
    assert "tag_l = 'X'" in rendered
    assert is_id_like_column("unique_id") is True
    assert is_id_like_column("customer_key") is True
    assert is_id_like_column("first_name") is False


@pytest.mark.asyncio
async def test_p11_or_autosplit_equijoin_anchor_and_routes(client: AsyncClient) -> None:
    """Verify P-11 top-level OR auto-split, BLOCKING_NO_EQUI_JOIN endpoint code, and arrays_to_explode compilation."""
    assert split_top_level_or_rules("l.city = r.city OR l.state = r.state") == ["l.city = r.city", "l.state = r.state"]
    assert len(split_top_level_or_rules("(l.a = r.a OR l.b = r.b) AND l.c = r.c")) == 1

    norm = validate_blocking_sql("first_name_l = first_name_r AND dob_l = dob_r;")
    assert "l." in norm
    assert "r." in norm
    assert not norm.endswith(";")
    norm_intersect = validate_blocking_sql("list_intersect(l.p, r.p) > 0").lower()
    assert "list_intersect" in norm_intersect or "array_intersect" in norm_intersect
    assert "array_has_any" in validate_blocking_sql("array_has_any(l.t, r.t)").lower()

    v_ok = (await client.post("/api/v1/blocking/validate", json={"rule_sql": "l.a = r.a OR l.b = r.b"})).json()
    assert v_ok["valid"] is True
    assert len(v_ok["normalized_rules"]) == 2
    v_bad = (await client.post("/api/v1/blocking/validate", json={"rule_sql": "l.a > r.a"})).json()
    assert v_bad["code"] == "BLOCKING_NO_EQUI_JOIN"

    saved_rules = (
        await client.put("/api/v1/blocking/rules", json=[{"id": "rc", "rule_sql": "l.a = r.a OR l.b = r.b"}])
    ).json()
    assert [r["id"] for r in saved_rules] == ["rc_1", "rc_2"]
    r_err = await client.put("/api/v1/blocking/rules", json=[{"id": "b", "rule_sql": "l.a > r.a"}])
    assert r_err.status_code == 400
    assert r_err.json()["code"] == "BLOCKING_NO_EQUI_JOIN"

    compiled = compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [
                {
                    "output_column_name": "fn",
                    "comparison_levels": [
                        {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
                        {"sql_condition": '"fn_l" = "fn_r"'},
                        {"sql_condition": "ELSE"},
                    ],
                }
            ],
            "blocking_rules": [{"rule_sql": "array_has_any(l.dm, r.dm)", "arrays_to_explode": ["dm"]}],
        }
    )
    assert compiled["blocking_rules_to_generate_predictions"][0]["arrays_to_explode"] == ["dm"]


def test_p11_counts_skew_arrays_and_suggestions(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify count_comparisons, detect_block_skew on scalar/array rules, and blocking suggestions excluding internal/truth columns."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ded (unique_id INT, grp VARCHAR); INSERT INTO ded SELECT range,'G1' FROM range(10); INSERT INTO ded SELECT range+10,'G2' FROM range(20); "
        "CREATE TABLE hot (unique_id INT, k VARCHAR); INSERT INTO hot SELECT range, NULL FROM range(50); INSERT INTO hot SELECT range+50, 'H10' FROM range(10);"
    )
    assert count_comparisons(con, "ded", ["l.grp = r.grp"], link_type="dedupe_only")[0].pair_count == 235
    skew = detect_block_skew(con, "hot", "k_l = k_r", limit=3)
    assert skew[0].block_key == "H10"
    assert skew[0].block_size == 10

    con.execute(
        "CREATE TABLE tag_hot (unique_id INT, tags VARCHAR[]); INSERT INTO tag_hot VALUES (1, ['a','b']), (2, ['b','c']), (3, ['b']), (4, ['z']);"
    )
    arr_rules: tuple[str | dict[str, Any], ...] = (
        "array_has_any(l.tags, r.tags)",
        "len(list_intersect(l.tags, r.tags)) > 0",
        {"rule_sql": "l.tags = r.tags", "arrays_to_explode": ["tags"]},
    )
    for arr_rule in arr_rules:
        arr_skew = detect_block_skew(con, "tag_hot", arr_rule, limit=2)
        assert arr_skew[0].block_key == "b"
        assert arr_skew[0].block_size == 3

    with ProjectStore(tmp_path / "bsug") as st:
        st.initialize_layout("Suggestions")
        sc = st.get_duckdb_connection()
        sc.execute(
            "CREATE TABLE src_t1 (__row BIGINT, unique_id INT, fn VARCHAR, sn VARCHAR, cluster BIGINT); "
            "INSERT INTO src_t1 VALUES (0,1,'Alice','Smith',10),(1,2,'Bob','Smith',10); "
            "CREATE TABLE src_t2 (__row BIGINT, unique_id INT, fn VARCHAR, sn VARCHAR, cluster BIGINT); "
            "INSERT INTO src_t2 VALUES (0,10,'Carol','Smith',10),(1,20,'Dave','Jones',20);"
        )
        st.write_config(
            {"link_mode": "link_and_dedupe", "sources": [{"name": "t1", "truth_col": "cluster"}, {"name": "t2"}]}
        )
        ar = analyse_blocking_rules(
            req=BlockingAnalysisRequest(rules=[BlockingRule(id="r1", rule_sql="l.sn = r.sn")]), store=st
        )
        assert ar.results[0].pair_count == 3
        sugs = get_blocking_suggestions(store=st)
        assert sugs
        assert all("__row" not in s.rule_sql and "cluster" not in s.rule_sql for s in sugs)


@pytest.mark.asyncio
async def test_blocking_suggestions_corrupt_view_returns_422_problem(
    client: AsyncClient, temp_project_store: ProjectStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify PA3-A4-02 surfaces DuckDB/view failures in GET /api/v1/blocking/suggestions as RFC 9457 422 instead of empty []."""
    empty_resp = await client.get("/api/v1/blocking/suggestions")
    assert empty_resp.status_code == 200
    assert empty_resp.json() == []

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_broken_base (unique_id INT, fn VARCHAR); INSERT INTO src_broken_base VALUES (1, 'Alice');"
    )
    con.execute("CREATE VIEW norm_broken AS SELECT * FROM src_broken_base;")
    con.execute("DROP TABLE src_broken_base;")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "broken"}]})

    caplog.clear()
    err_resp = await client.get("/api/v1/blocking/suggestions")
    assert err_resp.status_code == 422
    body = err_resp.json()
    assert body["code"] == "BLOCKING_SUGGESTIONS_FAILED"
    assert "Failed to compute blocking suggestions" in caplog.text


def test_disjunctive_array_blocking_preserves_null_empty_and_counts_or_branches(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify disjunctive array blocking does not explode inside OR and count_comparisons expands top-level OR branches."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE br_or (unique_id INT, city VARCHAR, zip VARCHAR, tags VARCHAR[]); "
        "INSERT INTO br_or VALUES (1, 'NY', '10001', NULL), (2, 'NY', '10001', []), (3, 'NY', '10002', ['a', 'b']), (4, 'NY', '10003', ['b']), (5, 'LA', '10001', NULL);"
    )
    rule = CustomRule("l.city = r.city AND (l.zip = r.zip OR array_has_any(l.tags, r.tags))")

    compiled = compile_settings_dict(
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("city")], "blocking_rules": [rule]}
    )
    explicit_arr = create_custom_blocking_rule(rule.sql_condition, arrays_to_explode=["tags"])
    linker = create_splink_linker(
        con,
        "br_or",
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("city")], "blocking_rules": [rule]},
        validate_settings=False,
    )
    pairs = sorted((r["unique_id_l"], r["unique_id_r"]) for r in linker.inference.predict().as_record_list())
    counts = count_comparisons(con, "br_or", ["l.zip = r.zip OR array_has_any(l.tags, r.tags)"])

    assert not compiled["blocking_rules_to_generate_predictions"][0].get("arrays_to_explode")
    assert isinstance(explicit_arr, CustomRule)
    assert "array_has_any" in explicit_arr.sql_condition.lower()
    assert pairs == [(1, 2), (3, 4)]
    assert [(c.rule_id, c.pair_count, c.cumulative_pair_count) for c in counts] == [
        ("rule_1_1", 3, 3),
        ("rule_1_2", 1, 4),
    ]


@pytest.mark.asyncio
async def test_analyse_blocking_rules_preserves_caller_id_for_or_rules(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify POST /api/v1/blocking/analyse aggregates OR branches under the caller rule.id and zeroes disabled rules."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_or_a (unique_id INT, a VARCHAR, b VARCHAR); INSERT INTO src_or_a VALUES (1,'A1','B1'),(2,'A1','B2'),(3,'A2','B3'),(4,'A3','B3'),(5,'A4','B3')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "or_a"}]}
    )
    payload = {
        "rules": [
            {"id": "or_en", "rule_sql": "l.a = r.a OR l.b = r.b", "enabled": True},
            {"id": "or_dis", "rule_sql": "l.a = r.a OR l.b = r.b", "enabled": False},
        ]
    }

    resp = await client.post("/api/v1/blocking/analyse", json=payload)

    assert resp.status_code == 200
    assert resp.json()["results"] == [
        {"rule_id": "or_en", "pair_count": 4, "cached_pairs_count": 4, "skew_estimate": 0.6},
        {"rule_id": "or_dis", "pair_count": 0, "cached_pairs_count": 0, "skew_estimate": 0.0},
    ]


def test_count_comparisons_multisource_asymmetric_and_non_first_uid(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify count_comparisons handles multi-source asymmetric schemas, non-first-column UIDs via cfg, and __fuse_uid synthesis."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ms_cfg_a (fn VARCHAR, person_id INT, email VARCHAR); INSERT INTO ms_cfg_a VALUES ('Alice', 1, 'a@x'), ('Bob', 2, 'b@x'); "
        "CREATE TABLE ms_cfg_b (fn VARCHAR, person_id INT, phone VARCHAR); INSERT INTO ms_cfg_b VALUES ('Alice', 10, '555'), ('Carol', 20, '999'); "
        "CREATE TABLE ms_no_uid_a (fn VARCHAR, id_a INT, email VARCHAR); INSERT INTO ms_no_uid_a VALUES ('Alice', 1, 'a@x'), ('Alice', 2, 'b@x'); "
        "CREATE TABLE ms_no_uid_b (fn VARCHAR, id_b INT, phone VARCHAR); INSERT INTO ms_no_uid_b VALUES ('Alice', 10, '555'); "
        "CREATE TABLE ms_diff_uid_a (fn VARCHAR, id_a INT); INSERT INTO ms_diff_uid_a VALUES ('Alice', 1), ('Alice', 2); "
        "CREATE TABLE ms_diff_uid_b (fn VARCHAR, id_a INT, id_b INT); INSERT INTO ms_diff_uid_b VALUES ('Alice', 1, 10);"
    )

    res_cfg = count_comparisons(
        con,
        {"a": "ms_cfg_a", "b": "ms_cfg_b"},
        ["l.fn = r.fn", "l.email = r.email"],
        link_type="link_only",
        cfg={"unique_id_column_name": "person_id"},
    )
    res_synth = count_comparisons(
        con, {"a": "ms_no_uid_a", "b": "ms_no_uid_b"}, ["l.fn = r.fn", "l.email = r.email"], link_type="link_and_dedupe"
    )
    res_partial = count_comparisons(
        con,
        {"a": "ms_no_uid_a", "b": "ms_no_uid_b"},
        ["l.fn = r.fn"],
        link_type="link_and_dedupe",
        cfg={"sources": [{"name": "ms_no_uid_a"}, {"name": "ms_no_uid_b", "unique_id_col": "id_b"}]},
    )
    res_diff = count_comparisons(
        con,
        {"a": "ms_diff_uid_a", "b": "ms_diff_uid_b"},
        ["l.fn = r.fn"],
        link_type="link_and_dedupe",
        cfg={
            "sources": [
                {"name": "ms_diff_uid_a", "unique_id_col": "id_a"},
                {"name": "ms_diff_uid_b", "unique_id_col": "id_b"},
            ]
        },
    )

    assert [(r.pair_count, r.cumulative_pair_count) for r in res_cfg] == [(1, 1), (0, 1)]
    assert [(r.pair_count, r.cumulative_pair_count) for r in res_synth] == [(3, 3), (0, 3)]
    assert [(r.pair_count, r.cumulative_pair_count) for r in res_partial] == [(3, 3)]
    assert [(r.pair_count, r.cumulative_pair_count) for r in res_diff] == [(3, 3)]


def test_or_split_filters_arrays_to_explode_per_branch(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify _build_blocking_rule_creator, expand_blocking_rule, and count_comparisons filter arrays_to_explode per OR branch."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE br_arr_or (unique_id INT, zip VARCHAR, tags VARCHAR[], emails VARCHAR[]); "
        "INSERT INTO br_arr_or VALUES (1, '10001', NULL, ['x@a']), (2, '10001', [], ['y@b']), (3, '20001', ['t1'], ['x@a']), (4, '30001', ['t1'], ['z@c']);"
    )

    compiled = compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [cl.ExactMatch("zip")],
            "blocking_rules": [
                {"rule_sql": "l.zip = r.zip OR array_has_any(l.tags, r.tags)", "arrays_to_explode": ["tags"]},
                {
                    "rule_sql": "array_has_any(l.tags, r.tags) OR array_has_any(l.emails, r.emails)",
                    "arrays_to_explode": ["tags"],
                },
            ],
        }
    )
    brs = compiled["blocking_rules_to_generate_predictions"]
    expanded = expand_blocking_rule(
        {"rule_sql": "l.zip = r.zip OR array_has_any(l.tags, r.tags)", "arrays_to_explode": ["tags"]}
    )
    expanded_explicit = expand_blocking_rule(
        {
            "rule_sql": "array_has_any(l.tags, r.tags) OR array_has_any(l.emails, r.emails)",
            "arrays_to_explode": ["tags"],
        }
    )
    cnt_or = count_comparisons(
        con,
        "br_arr_or",
        [{"rule_sql": "l.zip = r.zip OR array_has_any(l.tags, r.tags)", "arrays_to_explode": ["tags"]}],
    )
    cnt_no_infer = count_comparisons(
        con,
        "br_arr_or",
        [
            {
                "rule_sql": "array_has_any(l.tags, r.tags) OR array_has_any(l.emails, r.emails)",
                "arrays_to_explode": ["tags"],
            }
        ],
    )
    linker = create_splink_linker(
        con,
        "br_arr_or",
        {
            "link_type": "dedupe_only",
            "comparisons": [cl.ExactMatch("zip")],
            "blocking_rules": [
                {"rule_sql": "l.zip = r.zip OR array_has_any(l.tags, r.tags)", "arrays_to_explode": ["tags"]}
            ],
        },
        validate_settings=False,
    )
    pairs = sorted((r["unique_id_l"], r["unique_id_r"]) for r in linker.inference.predict().as_record_list())

    assert brs[0].get("arrays_to_explode") == []
    assert brs[1]["arrays_to_explode"] == ["tags"]
    assert brs[2]["arrays_to_explode"] == ["tags"]
    assert brs[3].get("arrays_to_explode") == []
    assert "array_has_any" in brs[3]["blocking_rule"].lower()
    assert expanded == [
        "l.zip = r.zip",
        {"blocking_rule": "ARRAY_HAS_ANY(l.tags, r.tags)", "arrays_to_explode": ["tags"]},
    ]
    assert expanded_explicit == [
        {"blocking_rule": "ARRAY_HAS_ANY(l.tags, r.tags)", "arrays_to_explode": ["tags"]},
        {"blocking_rule": "ARRAY_HAS_ANY(l.emails, r.emails)", "arrays_to_explode": []},
    ]
    assert [(r.pair_count, r.cumulative_pair_count) for r in cnt_or] == [(1, 1), (1, 2)]
    assert [(r.pair_count, r.cumulative_pair_count) for r in cnt_no_infer] == [(1, 1), (1, 2)]
    assert pairs == [(1, 2), (3, 4)]


@pytest.mark.asyncio
async def test_validate_rules_or_400_and_analyse_or_array_scalar_preserves_null_empty_rows(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify validate_rules_or_400 filters unreferenced arrays_to_explode on OR branches without dropping NULL/empty array rows."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_or_arr (unique_id INT, zip VARCHAR, tags VARCHAR[]); INSERT INTO src_or_arr VALUES (1, '10001', NULL), (2, '10001', []), (3, '20001', ['t1']), (4, '30001', ['t1']), (5, '40001', ['t2']);"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "or_arr"}]}
    )
    mixed_rule = BlockingRule(
        id="mix", rule_sql="l.zip = r.zip OR array_has_any(l.tags, r.tags)", arrays_to_explode=["tags"]
    )
    none_rule = BlockingRule(id="none_arr", rule_sql="l.zip = r.zip OR l.tags = r.tags", arrays_to_explode=None)

    assert filter_branch_arrays("l.zip = r.zip", None) is None
    assert filter_branch_arrays("l.zip = r.zip", ["tags"]) == []
    validated = validate_rules_or_400([mixed_rule, none_rule])
    compiled = compile_settings_dict(
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("zip")], "blocking_rules": validated[:2]}
    )
    linker = create_splink_linker(
        con,
        "src_or_arr",
        {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("zip")], "blocking_rules": validated[:2]},
        validate_settings=False,
    )
    pairs = sorted((r["unique_id_l"], r["unique_id_r"]) for r in linker.inference.predict().as_record_list())
    analyse_resp = await client.post("/api/v1/blocking/analyse", json={"rules": [mixed_rule.model_dump()]})
    put_resp = await client.put("/api/v1/blocking/rules", json=[mixed_rule.model_dump()])

    assert [(r.id, r.arrays_to_explode) for r in validated] == [
        ("mix_1", []),
        ("mix_2", ["tags"]),
        ("none_arr_1", None),
        ("none_arr_2", None),
    ]
    assert [br.get("arrays_to_explode") for br in compiled["blocking_rules_to_generate_predictions"]] == [[], ["tags"]]
    assert pairs == [(1, 2), (3, 4)]
    assert analyse_resp.status_code == 200
    assert analyse_resp.json()["results"] == [
        {"rule_id": "mix", "pair_count": 2, "cached_pairs_count": 2, "skew_estimate": 0.4}
    ]
    assert put_resp.status_code == 200
    assert [(r["id"], r["arrays_to_explode"]) for r in put_resp.json()] == [("mix_1", []), ("mix_2", ["tags"])]


@pytest.mark.asyncio
async def test_skew_cache_key_and_persistence_with_empty_arrays_to_explode(
    client: AsyncClient, temp_project_store: ProjectStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify skew_cache_key includes |arr= for arrays_to_explode=[] and PA2-A4-01 never poisons cache with 0.0 on skew failure."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_skew (unique_id INT, zip VARCHAR, tags VARCHAR[]); INSERT INTO src_skew VALUES (1, '10001', ['a']), (2, '10001', ['a']), (3, '20001', ['b']), (4, '30001', ['c']);"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "skew"}]}
    )
    r_none = BlockingRule(id="r1", rule_sql="l.zip = r.zip", arrays_to_explode=None)
    r_empty = BlockingRule(id="r1", rule_sql="l.zip = r.zip", arrays_to_explode=[])
    r_arr_empty = BlockingRule(id="r2", rule_sql="ARRAY_HAS_ANY(l.tags, r.tags)", arrays_to_explode=[])
    pfx = blocking_cache_prefix(["src_skew"], "dedupe_only", None, 42, 4, con=con, store=temp_project_store)

    key_none = skew_cache_key(r_none, pfx)
    key_empty = skew_cache_key(r_empty, pfx)
    key_arr_empty = skew_cache_key(r_arr_empty, pfx)
    caplog.clear()
    first_resp = await client.post(
        "/api/v1/blocking/analyse", json={"rules": [r_empty.model_dump(), r_arr_empty.model_dump()]}
    )
    with temp_project_store.get_sqlite_session() as sess:
        rows = {
            row.rule_hash: (row.input_fingerprint, row.est_pairs, row.largest_block_json)
            for row in sess.scalars(select(BlockingCache)).all()
        }
    with patch("fused_engine.api.routers.blocking.detect_block_skew") as mock_skew:
        second_resp = await client.post("/api/v1/blocking/analyse", json={"rules": [r_empty.model_dump()]})

    assert expand_blocking_rule(r_empty) == [{"blocking_rule": "l.zip = r.zip", "arrays_to_explode": []}]
    assert key_none != key_empty
    assert key_empty == hashlib.sha256(f"{pfx}|l.zip = r.zip|arr=".encode()).hexdigest()
    assert key_arr_empty == hashlib.sha256(f"{pfx}|ARRAY_HAS_ANY(l.tags, r.tags)|arr=".encode()).hexdigest()
    assert first_resp.status_code == 200
    assert first_resp.json()["results"] == [
        {"rule_id": "r1", "pair_count": 1, "cached_pairs_count": 1, "skew_estimate": 0.5},
        {"rule_id": "r2", "pair_count": 1, "cached_pairs_count": 1, "skew_estimate": 0.0},
    ]
    assert "Block skew detection failed for rule 'r2'" in caplog.text
    assert len(rows) == 2
    assert rows[key_empty][0] == f"{pfx}|l.zip = r.zip|arr="
    assert rows[key_empty][1] == 1
    lb0 = rows[key_empty][2]
    assert isinstance(lb0, dict)
    assert lb0["skew_estimate"] == 0.5
    assert rows[key_arr_empty][1] == 1
    assert rows[key_arr_empty][2] is None
    mock_skew.assert_not_called()
    assert second_resp.status_code == 200


def test_validate_rules_or_400_rejects_whitespace_sql() -> None:
    """Verify validate_rules_or_400 rejects whitespace-only rule_sql instead of silently dropping the rule."""
    rule = BlockingRule(id="ws", rule_sql="   \t\n")
    with pytest.raises(HTTPException) as exc_info:
        validate_rules_or_400([rule])
    assert exc_info.value.status_code == 400
    assert "cannot be empty" in str(exc_info.value.detail)


def test_extract_rule_sql_supports_custom_rule_and_blocking_rule_creator() -> None:
    """Verify extract_rule_sql reads sql_condition on CustomRule/dicts and falls back to get_blocking_rule('duckdb') on BlockingRuleCreator."""
    assert extract_rule_sql(CustomRule("l.a = r.a")) == "l.a = r.a"
    assert extract_rule_sql({"sql_condition": "l.b = r.b"}) == "l.b = r.b"
    assert extract_rule_sql(brl.block_on("city")) == 'l."city" = r."city"'


@pytest.mark.asyncio
async def test_analyse_overlapping_or_rule_deduplicates_union_and_clamps_sampled_estimates(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify overlapping OR rules report deduplicated union pair_count and sampled estimates clamp to total_possible_pairs."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_or_ov (unique_id INT, a VARCHAR, b VARCHAR, c VARCHAR); INSERT INTO src_or_ov VALUES (1,'X','Y','P'),(2,'X','Y','Q'),(3,'X','Y','R'),(4,'X','Y','S');"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "or_ov"}]}
    )
    r_disjoint = BlockingRule(id="r_c", rule_sql="l.c = r.c")
    r_overlap = BlockingRule(id="r_or", rule_sql="l.a = r.a OR l.b = r.b")

    resp_single = await client.post("/api/v1/blocking/analyse", json={"rules": [r_overlap.model_dump()]})
    resp_second = await client.post(
        "/api/v1/blocking/analyse", json={"rules": [r_disjoint.model_dump(), r_overlap.model_dump()]}
    )
    assert resp_single.status_code == 200
    assert resp_single.json()["total_possible_pairs"] == 6
    assert resp_single.json()["results"][0]["pair_count"] == 6
    assert resp_single.json()["cumulative_pair_count"] == 6
    assert resp_second.status_code == 200
    assert [r["pair_count"] for r in resp_second.json()["results"]] == [0, 6]

    con.execute(
        "CREATE TABLE sug_big (unique_id INT, k VARCHAR); INSERT INTO sug_big SELECT i, 'ALL' FROM range(1, 2001) t(i);"
    )
    with patch(
        "fused_engine.blocking.count_splink_comparisons_from_blocking_rules",
        return_value=[{"marginal_comparison_count": 9_999_999, "cumulative_comparison_count": 9_999_999}],
    ):
        clamped = count_comparisons(con, "sug_big", ["l.k = r.k"], record_sample_proportion=0.05)
    assert clamped[0].pair_count == 1_999_000
    assert clamped[0].cumulative_pair_count == 1_999_000

    with patch(
        "fused_engine.api.routers.blocking.count_table_rows",
        side_effect=lambda c, t, s=None: 1_000_001 if t == "sug_big" else 0,
    ):
        est_sug = estimate_suggestion_pairs(con, ["sug_big"], ["k"], "dedupe_only", [{"k": "k"}], seed=1)
    max_sug = 1_000_001 * 1_000_000 // 2
    assert est_sug <= max_sug
    temp_project_store.update_table_count("sug_big", 1_000_001)
    with patch("fused_engine.api.routers.blocking.compute_total_possible_pairs", return_value=500):
        est_clamped = estimate_suggestion_pairs(
            con, ["sug_big"], ["k"], "dedupe_only", [{"k": "k"}], seed=42, store=temp_project_store
        )
    assert est_clamped == 500


def test_rules_ast_validation_if_paren_dialect_and_equi_keys() -> None:
    """Kill AST, IF-condition, Paren-unnest, dialect, and _fmt_side_expr mutants in blocking/rules.py."""
    ast = normalize_sql_ast("l.a = r.a", known=None, dialect="sqlite")
    assert ast is not None
    assert str(ast.sql("sqlite")) == "l.a = r.a"

    with pytest.raises(ValueError, match="explicit length comparison"):
        validate_blocking_sql("l.a = r.a AND IF(list_intersect(l.tags, r.tags), 1, 0) = 1")
    assert validate_blocking_sql("l.a = r.a AND IF(l.b = 1, list_intersect(l.tags, r.tags), [1]) = [1]")
    assert validate_blocking_sql("(l.a = r.a)")
    assert validate_blocking_sql("((l.a = r.a) AND l.b = r.b)")

    assert validate_blocking_sql("l.a = r.a AND l.b = current_schema", dialect="bigquery")
    with pytest.raises(ValueError, match="Replacement scans"):
        validate_blocking_sql("l.a = r.a AND l.b = current_schema", dialect="".join(["duck", "db"]))

    col_ast = sqlglot.parse_one('l."select"', read="duckdb")
    assert rules_mod._fmt_side_expr(col_ast, qual="order") == '"order"."select"'
    assert rules_mod._equi_keys(sqlglot.parse_one("l.a = r.b", read="duckdb")) == ['"a"']


def test_rules_expand_and_filter_for_tables_edges(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill OR-branch array preservation, AST normalization inference, and single-col filter_rules_for_tables mutants."""
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE t_fn (fn VARCHAR); INSERT INTO t_fn VALUES ('Ada'), ('Ada');")

    exp_keep = expand_blocking_rule({"rule_sql": "l.zip = r.zip OR l.tags = r.tags", "arrays_to_explode": ["tags"]})
    assert exp_keep == ["l.zip = r.zip", {"blocking_rule": "l.tags = r.tags", "arrays_to_explode": ["tags"]}]

    exp_lr = expand_blocking_rule(
        {"rule_sql": "l.zip = r.zip OR array_has_any(tags_l, tags_r)", "arrays_to_explode": ["other"]}
    )
    assert exp_lr == ["l.zip = r.zip", {"blocking_rule": "ARRAY_HAS_ANY(tags_l, tags_r)", "arrays_to_explode": []}]

    assert filter_rules_for_tables(con, ["t_fn"], ["l.fn = r.fn", "l.missing = r.missing"]) == ["l.fn = r.fn"]
    assert filter_rules_for_tables(con, ["t_fn"], ["l.fn = r.fn AND flag = 1", "l.missing = r.missing"]) == [
        "l.fn = r.fn AND flag = 1"
    ]


def test_rules_uid_resolution_and_normalization_edges(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill _resolve_count_uid and _normalize_blocking_rules mutants across raw_uid, cfg_uids, and _l/_r rules."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ru_a (unique_id INT, alt_id INT, fn VARCHAR); INSERT INTO ru_a VALUES (1, 1, 'Ada'), (1, 2, 'Ada'); "
        "CREATE TABLE ru_b (unique_id INT, alt_id INT, fn VARCHAR); INSERT INTO ru_b VALUES (10, 10, 'Ada'); "
        "CREATE TABLE ru_empty (other_id INT, fn VARCHAR); "
        "CREATE TABLE ru_non_id (tag_txt INT, fn VARCHAR); INSERT INTO ru_non_id VALUES (1, 'Ada'), (1, 'Ada'); "
        "CREATE TABLE ru_sa (person_id INT, fn VARCHAR); INSERT INTO ru_sa VALUES (1, 'Ada'), (1, 'Ada'); "
        "CREATE TABLE ru_sb (other_id INT, person_id INT, fn VARCHAR); INSERT INTO ru_sb VALUES (10, 10, 'Ada'); "
        "CREATE TABLE ru_na (custom_col INT, fn VARCHAR); INSERT INTO ru_na VALUES (1, 'Ada'), (1, 'Ada'); "
        "CREATE TABLE ru_nb (custom_col INT, fn VARCHAR); INSERT INTO ru_nb VALUES (10, 'Ada');"
    )

    assert (
        count_comparisons(con, ["ru_a", "ru_b"], ["l.fn = r.fn"], link_type="link_and_dedupe", unique_id_col="alt_id")[
            0
        ].pair_count
        == 3
    )
    assert (
        count_comparisons(
            con, ["ru_a", "ru_b"], ["l.fn = r.fn"], link_type="link_and_dedupe", unique_id_col="unique_id"
        )[0].pair_count
        == 2
    )
    assert count_comparisons(con, ["ru_a", "ru_b"], ["l.fn = r.fn"], link_type="link_and_dedupe")[0].pair_count == 2
    assert count_comparisons(con, ["ru_sa", "ru_sb"], ["l.fn = r.fn"], link_type="link_and_dedupe")[0].pair_count == 3
    assert (
        count_comparisons(
            con,
            ["ru_na", "ru_nb"],
            ["l.fn = r.fn"],
            link_type="link_and_dedupe",
            cfg={"unique_id_column_name": "custom_col"},
        )[0].pair_count
        == 2
    )
    assert (
        count_comparisons(con, ["ru_non_id", "ru_empty"], ["l.fn = r.fn"], link_type="link_and_dedupe")[0].pair_count
        == 0
    )
    assert rules_mod._resolve_count_uid(con, ["ru_a", "ru_empty"], "dedupe_only", None, None) == "unique_id"
    assert [r.rule_id for r in count_comparisons(con, "ru_a", ["fn_l = fn_r", "alt_id_l = alt_id_r"])] == [
        "rule_1",
        "rule_2",
    ]


def test_fuse_double_metaphone_blocking_validation_and_join_on() -> None:
    """Verify fuse_double_metaphone blocking rule passes AST validation and executes cleanly in JOIN ON and count_comparisons."""
    rule_sql = (
        'fuse_double_metaphone(CAST(l."name" AS VARCHAR))[1] = fuse_double_metaphone(CAST(r."name" AS VARCHAR))[1]'
    )
    validated = validate_blocking_sql(rule_sql)
    assert "fuse_double_metaphone" in validated.lower()

    con = duckdb.connect(":memory:")
    try:
        register_phonetic_udfs(con)
        register_sql_macros(con)
        con.execute(
            "CREATE TABLE dm_blk (unique_id INT, name VARCHAR); "
            "INSERT INTO dm_blk VALUES (1, 'John Smith'), (2, 'Jon Smyth'), (3, 'Acme Corp'), (4, 'Akme Korp'), (5, 'Mary Jane Watson'), (6, '12345'), (7, NULL);"
        )
        pairs = con.execute(
            f"SELECT l.unique_id, r.unique_id FROM dm_blk l JOIN dm_blk r ON {validated} AND l.unique_id < r.unique_id ORDER BY 1, 2"
        ).fetchall()
        assert pairs == [(1, 2), (3, 4)]

        counts = count_comparisons(con, "dm_blk", [validated], link_type="dedupe_only")
        assert [(c.rule_id, c.pair_count, c.cumulative_pair_count) for c in counts] == [("rule_1", 2, 2)]
    finally:
        con.close()
