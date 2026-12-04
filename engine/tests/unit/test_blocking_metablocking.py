"""Unit and edge-case tests for pre-Splink ARCS RCNP and CBS CNP meta-blocking."""

from __future__ import annotations

from typing import Any

import duckdb
import pytest
import sqlglot
from sqlglot import exp

from fused_engine.blocking import MetaBlockingResult, build_arcs_metablocking_sql, prune_candidate_pairs_metablocking


def _fetch_pairs(con: duckdb.DuckDBPyConnection, table_name: str) -> list[tuple[Any, Any]]:
    q_tbl = sqlglot.exp.to_identifier(table_name).sql(dialect="duckdb", identify=True)
    rows = con.execute(f"SELECT unique_id_l, unique_id_r FROM {q_tbl} ORDER BY unique_id_l, unique_id_r").fetchall()
    return [(r[0], r[1]) for r in rows]


def test_arcs_rcnp_caps_mega_blocks_and_ignores_blanks() -> None:
    # Arrange
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE people (unique_id BIGINT, b1 VARCHAR, b2 VARCHAR)")
    rows = [(1, "mega", "tight"), (2, "mega", "tight"), (3, "mega", "solo"), (4, "mega", None), (5, "mega", "   "), (6, "", ""), (7, None, "")]
    con.executemany("INSERT INTO people VALUES (?, ?, ?)", rows)

    # Act
    res = prune_candidate_pairs_metablocking(con, "people", ["b1", "b2"], mode="arcs_rcnp", k=15, max_block_size=4, output_table="mb_mega")

    # Assert
    assert isinstance(res, MetaBlockingResult)
    assert res.mode == "arcs_rcnp"
    assert res.output_table == "mb_mega"
    assert res.pair_count == 1
    assert _fetch_pairs(con, "mb_mega") == [(1, 2)]


def test_arcs_rcnp_enforces_reciprocal_symmetry_and_arcs_weighting() -> None:
    # Arrange: (10, 20) shares 1 tight block sz=2 (ARCS=1.0, CBS=1) with tight neighbor 20 > loose neighbors 1..5.
    # (1, 10) shares 2 loose blocks sz=4 each (ARCS=1/6+1/6=1/3, CBS=2), so ARCS picks (10, 20) while CBS picks (1, 10).
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE recs (unique_id BIGINT, bk_tight VARCHAR, bk_loose1 VARCHAR, bk_loose2 VARCHAR)")
    con.executemany("INSERT INTO recs VALUES (?, ?, ?, ?)", [(1, None, "l1", "l2"), (2, None, "l1", None), (3, None, "l1", None), (4, None, None, "l2"), (5, None, None, "l2"), (10, "t1", "l1", "l2"), (20, "t1", None, None)])

    # Act
    res_arcs = prune_candidate_pairs_metablocking(con, "recs", ["bk_tight", "bk_loose1", "bk_loose2"], mode="arcs_rcnp", k=1)
    res_cbs = prune_candidate_pairs_metablocking(con, "recs", ["bk_tight", "bk_loose1", "bk_loose2"], mode="cbs_cnp", k=1)

    # Assert: ARCS RCNP keeps only reciprocal tight pair (10, 20); CBS CNP ranks (1, 10) above (10, 20) and keeps one-way edges.
    assert res_arcs.pair_count == 1
    assert _fetch_pairs(con, res_arcs.output_table) == [(10, 20)]
    assert (1, 10) in _fetch_pairs(con, res_cbs.output_table)


def test_max_block_size_two_boundary_keeps_size_two_blocks_and_drops_size_three() -> None:
    # Arrange: pair (1, 2) forms a size-2 block; (3, 4, 5) forms a size-3 block that exceeds max_block_size=2.
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE recs (unique_id BIGINT, bk VARCHAR)")
    con.executemany("INSERT INTO recs VALUES (?, ?)", [(1, "pair"), (2, "pair"), (3, "triple"), (4, "triple"), (5, "triple")])

    # Act
    res = prune_candidate_pairs_metablocking(con, "recs", ["bk"], mode="arcs_rcnp", k=5, max_block_size=2)

    # Assert
    assert res.pair_count == 1
    assert _fetch_pairs(con, res.output_table) == [(1, 2)]


def test_cbs_cnp_recall_mode_retains_non_reciprocal_common_block_edges() -> None:
    # Arrange: same asymmetric graph with k=1; CBS CNP keeps any pair in either endpoint's top-1.
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE recs (unique_id BIGINT, bk_tight VARCHAR, bk_loose VARCHAR)")
    con.executemany("INSERT INTO recs VALUES (?, ?, ?)", [(1, "t1", None), (2, "t1", "l1"), (3, None, "l1"), (4, None, "l1")])

    # Act
    res = prune_candidate_pairs_metablocking(con, "recs", ["bk_tight", "bk_loose"], mode="cbs_cnp", k=1)

    # Assert: (1,2), (2,3), and (2,4) all survive non-reciprocal top-1 (higher recall than ARCS RCNP).
    assert res.mode == "cbs_cnp"
    assert res.pair_count == 3
    assert _fetch_pairs(con, res.output_table) == [(1, 2), (2, 3), (2, 4)]


def test_exact_key_union_preserves_matches_and_deduplicates() -> None:
    # Arrange: (3, 4) is pruned by ARCS RCNP (k=1) and also sits in a capped mega-block,
    # but shares an exact email; (1, 2) matches both meta-blocking and exact email (must not duplicate).
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE recs (unique_id BIGINT, bk1 VARCHAR, bk2 VARCHAR, email VARCHAR)")
    con.executemany("INSERT INTO recs VALUES (?, ?, ?, ?)", [(1, "t1", None, "a@example.com"), (2, "t1", "l1", "a@example.com"), (3, None, "l1", "b@example.com"), (4, None, "l1", "b@example.com")])

    # Act
    res = prune_candidate_pairs_metablocking(con, "recs", ["bk1", "bk2"], mode="arcs_rcnp", k=1, exact_key_rules=["l.email = r.email"])

    # Assert
    assert res.pair_count == 2
    assert _fetch_pairs(con, res.output_table) == [(1, 2), (3, 4)]


def test_exact_key_only_with_or_rule_and_string_ids() -> None:
    # Arrange
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE recs (rec_id VARCHAR, email VARCHAR, ssn VARCHAR)")
    con.executemany("INSERT INTO recs VALUES (?, ?, ?)", [("r_a", "x@example.com", "111"), ("r_b", "x@example.com", "222"), ("r_c", "z@example.com", "222")])

    # Act
    res = prune_candidate_pairs_metablocking(con, "recs", [], unique_id_col="rec_id", exact_key_rules=["l.email = r.email OR l.ssn = r.ssn"])

    # Assert
    assert res.pair_count == 2
    assert _fetch_pairs(con, res.output_table) == [("r_a", "r_b"), ("r_b", "r_c")]


def test_empty_input_table_returns_zero_pairs_with_expected_schema() -> None:
    # Arrange
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE empty_recs (unique_id BIGINT, surname VARCHAR, email VARCHAR)")

    # Act
    res_arcs = prune_candidate_pairs_metablocking(con, "empty_recs", ["surname"], mode="arcs_rcnp", exact_key_rules=["l.email = r.email"])
    res_cbs = prune_candidate_pairs_metablocking(con, "empty_recs", ["surname"], mode="cbs_cnp")

    # Assert
    assert res_arcs.pair_count == 0
    assert res_cbs.pair_count == 0
    assert _fetch_pairs(con, res_arcs.output_table) == []
    assert _fetch_pairs(con, res_cbs.output_table) == []
    assert "BETWEEN 2 AND 400" in res_arcs.sql
    assert "<= 15" in res_arcs.sql


def test_sql_identifier_safety_quotes_reserved_and_spaced_names() -> None:
    # Arrange: table and column names with spaces and SQL keywords
    con = duckdb.connect(":memory:")
    con.execute('CREATE TABLE "select table" ("order" BIGINT, "first name" VARCHAR)')
    con.executemany('INSERT INTO "select table" VALUES (?, ?)', [(10, "Ada"), (20, "Ada")])

    # Act
    res = prune_candidate_pairs_metablocking(con, "select table", ["first name"], unique_id_col="order", output_table="out table")

    # Assert
    assert res.pair_count == 1
    assert _fetch_pairs(con, "out table") == [(10, 20)]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mode": "blast"}, "Unsupported meta-blocking mode"),
        ({"k": 0}, "k must be an integer >= 1"),
        ({"k": True}, "k must be an integer >= 1"),
        ({"max_block_size": 1}, "max_block_size must be an integer >= 2"),
        ({"max_block_size": False}, "max_block_size must be an integer >= 2"),
        ({"block_columns": [], "exact_key_rules": None}, "At least one block_column or exact_key_rule"),
        ({"input_table": "bad\x00name"}, "Invalid SQL identifier"),
        ({"unique_id_col": ""}, "Invalid SQL identifier"),
        ({"exact_key_rules": ["1 = 1"]}, "BLOCKING_NO_EQUI_JOIN"),
        ({"exact_key_rules": ["l.a = r.a; DROP TABLE people"]}, "prohibited SQL"),
        ({"exact_key_rules": ["read_csv('x') = l.a"]}, "prohibited SQL"),
    ],
)
def test_build_metablocking_sql_rejects_invalid_params_and_unsafe_rules(kwargs: dict[str, Any], match: str) -> None:
    # Arrange
    call_kwargs: dict[str, Any] = {"input_table": "people", "block_columns": ["surname"], **kwargs}

    # Act & Assert
    with pytest.raises(ValueError, match=match):
        build_arcs_metablocking_sql(**call_kwargs)


def test_generated_sql_has_no_select_star_or_non_spillable_operators() -> None:
    # Arrange & Act
    sql_arcs = build_arcs_metablocking_sql("people", ["surname", "postcode"], mode="arcs_rcnp", exact_key_rules=["l.email = r.email"])
    sql_cbs = build_arcs_metablocking_sql("people", ["surname", "postcode"], mode="cbs_cnp")
    assert "BETWEEN 2 AND 400" in sql_arcs
    assert "<= 15" in sql_arcs

    # Assert: parse with sqlglot and check for SELECT * (Star outside COUNT) and banned non-spillable ops
    banned_funcs = {"list", "array_agg", "string_agg", "group_concat"}
    for sql in (sql_arcs, sql_cbs):
        tree = sqlglot.parse_one(sql, read="duckdb")
        for star in tree.find_all(exp.Star):
            assert isinstance(star.parent, exp.Count), f"Forbidden SELECT * found in SQL: {sql}"
        assert not list(tree.find_all(exp.Pivot)), "Forbidden PIVOT operator found"
        for fn in tree.find_all(exp.Func, exp.Anonymous):
            fname = (fn.name if isinstance(fn, exp.Anonymous) else (fn.sql_name() or fn.key)).lower()
            assert fname not in banned_funcs, f"Non-spillable operator {fname!r} found in SQL"
