"""Unit and property tests for pre-Splink ARCS RCNP and CBS CNP meta-blocking and deterministic __fuse_uid."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tests.conftest import capped_examples

if TYPE_CHECKING:
    from pathlib import Path

import duckdb
import pytest
import sqlglot
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlglot import exp

import fused_engine.blocking.metablocking as mb_mod
from fused_engine.blocking import (
    MetaBlockingLinkType,
    MetaBlockingResult,
    build_arcs_metablocking_sql,
    count_comparisons,
    prune_candidate_pairs_metablocking,
    split_metablocking_rule_keys,
    split_metablocking_rules,
)


def _fetch_pairs(con: duckdb.DuckDBPyConnection, table_name: str) -> list[tuple[Any, Any]]:
    q_tbl = sqlglot.exp.to_identifier(table_name).sql(dialect="duckdb", identify=True)
    rows = con.execute(f"SELECT unique_id_l, unique_id_r FROM {q_tbl} ORDER BY unique_id_l, unique_id_r").fetchall()
    return [(r[0], r[1]) for r in rows]


def _fetch_ms_pairs(con: duckdb.DuckDBPyConnection, table_name: str) -> list[tuple[str, Any, str, Any]]:
    q_tbl = sqlglot.exp.to_identifier(table_name).sql(dialect="duckdb", identify=True)
    rows = con.execute(
        f"SELECT source_dataset_l, unique_id_l, source_dataset_r, unique_id_r FROM {q_tbl} ORDER BY 1, 2, 3, 4"
    ).fetchall()
    return [(str(r[0]), r[1], str(r[2]), r[3]) for r in rows]


def test_arcs_rcnp_caps_mega_blocks_and_ignores_blanks() -> None:
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE people (unique_id BIGINT, b1 VARCHAR, b2 VARCHAR)")
    rows = [
        (1, "mega", "tight"),
        (2, "mega", "tight"),
        (3, "mega", "solo"),
        (4, "mega", None),
        (5, "mega", "   "),
        (6, "", ""),
        (7, None, ""),
    ]
    con.executemany("INSERT INTO people VALUES (?, ?, ?)", rows)

    res = prune_candidate_pairs_metablocking(
        con, "people", ["b1", "b2"], mode="arcs_rcnp", k=15, max_block_size=4, output_table="mb_mega"
    )

    assert isinstance(res, MetaBlockingResult)
    assert res.mode == "arcs_rcnp"
    assert res.output_table == "mb_mega"
    assert res.pair_count == 1
    assert _fetch_pairs(con, "mb_mega") == [(1, 2)]


def test_arcs_rcnp_enforces_reciprocal_symmetry_and_arcs_weighting() -> None:
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE recs (unique_id BIGINT, bk_tight VARCHAR, bk_loose1 VARCHAR, bk_loose2 VARCHAR)")
    con.executemany(
        "INSERT INTO recs VALUES (?, ?, ?, ?)",
        [
            (1, None, "l1", "l2"),
            (2, None, "l1", None),
            (3, None, "l1", None),
            (4, None, None, "l2"),
            (5, None, None, "l2"),
            (10, "t1", "l1", "l2"),
            (20, "t1", None, None),
        ],
    )

    res_arcs = prune_candidate_pairs_metablocking(
        con, "recs", ["bk_tight", "bk_loose1", "bk_loose2"], mode="arcs_rcnp", k=1
    )
    res_cbs = prune_candidate_pairs_metablocking(
        con, "recs", ["bk_tight", "bk_loose1", "bk_loose2"], mode="cbs_cnp", k=1
    )

    assert res_arcs.pair_count == 1
    assert _fetch_pairs(con, res_arcs.output_table) == [(10, 20)]
    assert (1, 10) in _fetch_pairs(con, res_cbs.output_table)


def test_max_block_size_two_boundary_keeps_size_two_blocks_and_drops_size_three() -> None:
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE recs (unique_id BIGINT, bk VARCHAR)")
    con.executemany(
        "INSERT INTO recs VALUES (?, ?)", [(1, "pair"), (2, "pair"), (3, "triple"), (4, "triple"), (5, "triple")]
    )

    res = prune_candidate_pairs_metablocking(con, "recs", ["bk"], mode="arcs_rcnp", k=5, max_block_size=2)

    assert res.pair_count == 1
    assert _fetch_pairs(con, res.output_table) == [(1, 2)]


def test_cbs_cnp_recall_mode_retains_non_reciprocal_common_block_edges() -> None:
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE recs (unique_id BIGINT, bk_tight VARCHAR, bk_loose VARCHAR)")
    con.executemany(
        "INSERT INTO recs VALUES (?, ?, ?)", [(1, "t1", None), (2, "t1", "l1"), (3, None, "l1"), (4, None, "l1")]
    )

    res = prune_candidate_pairs_metablocking(con, "recs", ["bk_tight", "bk_loose"], mode="cbs_cnp", k=1)

    assert res.mode == "cbs_cnp"
    assert res.pair_count == 3
    assert _fetch_pairs(con, res.output_table) == [(1, 2), (2, 3), (2, 4)]


def test_exact_key_union_preserves_matches_and_deduplicates() -> None:
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE recs (unique_id BIGINT, bk1 VARCHAR, bk2 VARCHAR, email VARCHAR)")
    con.executemany(
        "INSERT INTO recs VALUES (?, ?, ?, ?)",
        [
            (1, "t1", None, "a@example.com"),
            (2, "t1", "l1", "a@example.com"),
            (3, None, "l1", "b@example.com"),
            (4, None, "l1", "b@example.com"),
        ],
    )

    res = prune_candidate_pairs_metablocking(
        con, "recs", ["bk1", "bk2"], mode="arcs_rcnp", k=1, exact_key_rules=["l.email = r.email"]
    )

    assert res.pair_count == 2
    assert _fetch_pairs(con, res.output_table) == [(1, 2), (3, 4)]


def test_exact_key_only_with_or_rule_and_string_ids() -> None:
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE recs (rec_id VARCHAR, email VARCHAR, ssn VARCHAR)")
    con.executemany(
        "INSERT INTO recs VALUES (?, ?, ?)",
        [("r_a", "x@example.com", "111"), ("r_b", "x@example.com", "222"), ("r_c", "z@example.com", "222")],
    )

    res = prune_candidate_pairs_metablocking(
        con, "recs", [], unique_id_col="rec_id", exact_key_rules=["l.email = r.email OR l.ssn = r.ssn"]
    )

    assert res.pair_count == 2
    assert _fetch_pairs(con, res.output_table) == [("r_a", "r_b"), ("r_b", "r_c")]


def test_empty_input_table_returns_zero_pairs_with_expected_schema() -> None:
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE empty_recs (unique_id BIGINT, surname VARCHAR, email VARCHAR)")

    res_arcs = prune_candidate_pairs_metablocking(
        con, "empty_recs", ["surname"], mode="arcs_rcnp", exact_key_rules=["l.email = r.email"]
    )
    res_cbs = prune_candidate_pairs_metablocking(con, "empty_recs", ["surname"], mode="cbs_cnp")

    assert res_arcs.pair_count == 0
    assert res_cbs.pair_count == 0
    assert _fetch_pairs(con, res_arcs.output_table) == []
    assert _fetch_pairs(con, res_cbs.output_table) == []
    assert "BETWEEN 2 AND 400" in res_arcs.sql
    assert "<= 15" in res_arcs.sql


def test_sql_identifier_safety_quotes_reserved_and_spaced_names() -> None:
    con = duckdb.connect(":memory:")
    con.execute('CREATE TABLE "select table" ("order" BIGINT, "first name" VARCHAR)')
    con.executemany('INSERT INTO "select table" VALUES (?, ?)', [(10, "Ada"), (20, "Ada")])

    res = prune_candidate_pairs_metablocking(
        con, "select table", ["first name"], unique_id_col="order", output_table="out table"
    )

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
        ({"source_dataset_col": ""}, "Invalid SQL identifier"),
        ({"link_type": "link_only"}, "source_dataset_col is required"),
        ({"link_type": "bad_mode"}, "Unsupported link_type"),
        ({"exact_key_rules": ["1 = 1"]}, "BLOCKING_NO_EQUI_JOIN"),
        ({"exact_key_rules": ["l.a = r.a; DROP TABLE people"]}, "prohibited SQL"),
        ({"exact_key_rules": ["read_csv('x') = l.a"]}, "prohibited SQL"),
    ],
)
def test_build_metablocking_sql_rejects_invalid_params_and_unsafe_rules(kwargs: dict[str, Any], match: str) -> None:
    call_kwargs: dict[str, Any] = {"input_table": "people", "block_columns": ["surname"], **kwargs}
    with pytest.raises(ValueError, match=match):
        build_arcs_metablocking_sql(**call_kwargs)


def _assert_spillable_no_star(sql: str) -> None:
    banned_funcs = {"list", "array_agg", "string_agg", "group_concat"}
    tree = sqlglot.parse_one(sql, read="duckdb")
    for star in tree.find_all(exp.Star):
        assert isinstance(star.parent, exp.Count), f"Forbidden SELECT * found in SQL: {sql}"
    assert not list(tree.find_all(exp.Pivot)), "Forbidden PIVOT operator found"
    for fn in tree.find_all(exp.Func, exp.Anonymous):
        fname = (fn.name if isinstance(fn, exp.Anonymous) else (fn.sql_name() or fn.key)).lower()
        assert fname not in banned_funcs, f"Non-spillable operator {fname!r} found in SQL"


def test_generated_sql_has_no_select_star_or_non_spillable_operators() -> None:
    sql_arcs = build_arcs_metablocking_sql(
        "people", ["surname", "postcode"], mode="arcs_rcnp", exact_key_rules=["l.email = r.email"]
    )
    sql_cbs = build_arcs_metablocking_sql("people", ["surname", "postcode"], mode="cbs_cnp")
    sql_ms = build_arcs_metablocking_sql(
        "people", ["surname"], source_dataset_col="src", link_type="link_only", exact_key_rules=["l.email = r.email"]
    )
    assert "BETWEEN 2 AND 400" in sql_arcs
    assert "<= 15" in sql_arcs
    for sql in (sql_arcs, sql_cbs, sql_ms):
        _assert_spillable_no_star(sql)


def test_post_escape_dedup_null_uid_guard_and_multisource_link_modes() -> None:
    """Verify W3-S3-03: post-escape column dedup, NULL uid exclusion from block counts, and source_dataset_col link modes."""
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE people (src VARCHAR, unique_id BIGINT, surname VARCHAR, zip VARCHAR, email VARCHAR)")
    # Two NULL-uid rows with surname='Pair' must NOT inflate block size from 2 to 4 past max_block_size=2.
    con.executemany(
        "INSERT INTO people VALUES (?, ?, ?, ?, ?)",
        [
            ("a", 1, "Pair", "Z1", "m@x.com"),
            ("a", 2, "Pair", "Z2", None),
            ("a", None, "Pair", "Z1", "m@x.com"),
            ("b", None, "Pair", "Z1", "m@x.com"),
            ("b", 1, "Pair", "Z9", "m@x.com"),
            ("b", 2, "Other", "Z2", None),
        ],
    )
    # ['surname', '"surname"'] escapes to one column; if duplicated, (1, 2) on 'surname' would get CBS weight 2 and beat ('Z2')
    sql_dedup = build_arcs_metablocking_sql("people", ["surname", '"surname"'])
    assert sql_dedup.count("AS _b_rule") == 1

    single_null_safe = prune_candidate_pairs_metablocking(
        con, "people", ["surname"], max_block_size=2, output_table="mb_null_uid"
    )
    assert _fetch_pairs(con, single_null_safe.output_table) == [(1, 2)]

    # Multi-source colliding unique_id=1 across src='a' and src='b'
    lo_res = prune_candidate_pairs_metablocking(
        con,
        "people",
        ["surname"],
        source_dataset_col="src",
        link_type="link_only",
        exact_key_rules=["l.email = r.email"],
        output_table="mb_lo",
    )
    assert _fetch_ms_pairs(con, lo_res.output_table) == [("a", 1, "b", 1), ("a", 2, "b", 1)]

    ld_res = prune_candidate_pairs_metablocking(
        con,
        "people",
        ["surname"],
        source_dataset_col="src",
        link_type="link_and_dedupe",
        mode="cbs_cnp",
        output_table="mb_ld",
    )
    assert _fetch_ms_pairs(con, ld_res.output_table) == [("a", 1, "a", 2), ("a", 1, "b", 1), ("a", 2, "b", 1)]

    dd_res = prune_candidate_pairs_metablocking(
        con, "people", ["surname"], source_dataset_col="src", link_type="dedupe_only", output_table="mb_dd"
    )
    assert _fetch_ms_pairs(con, dd_res.output_table) == [("a", 1, "a", 2)]

    ex_only_ms = prune_candidate_pairs_metablocking(
        con,
        "people",
        [],
        source_dataset_col="src",
        link_type="link_only",
        exact_key_rules=["l.email = r.email"],
        output_table="mb_ex_ms",
    )
    assert _fetch_ms_pairs(con, ex_only_ms.output_table) == [("a", 1, "b", 1)]


def test_deterministic_fuse_uid_uses_row_col_or_ordered_window() -> None:
    """Verify M-03: count_comparisons synthesizes deterministic __fuse_uid from __row or ordered columns under parallel DuckDB."""
    con = duckdb.connect(":memory:")
    con.execute("SET preserve_insertion_order = false")
    con.execute(
        "CREATE TABLE t_row_a (__row INTEGER, fn VARCHAR, k1 VARCHAR); INSERT INTO t_row_a VALUES (10, 'Ada', 'x'), (20, 'Ada', 'x'); "
        "CREATE TABLE t_row_b (fn VARCHAR, k2 VARCHAR); INSERT INTO t_row_b VALUES ('Ada', 'x'), ('Bob', 'z'); "
        "CREATE TABLE t_norow_a (fn VARCHAR, k1 VARCHAR, grp INTEGER); INSERT INTO t_norow_a VALUES ('Ada', 'x', 1), ('Ada', 'x', 1); "
        "CREATE TABLE t_norow_b (fn VARCHAR, k2 VARCHAR); INSERT INTO t_norow_b VALUES ('Ada', 'y');"
    )
    res_with_row = count_comparisons(
        con, {"a": "t_row_a", "b": "t_row_b"}, ["l.fn = r.fn", "l.k1 = r.k1"], link_type="link_and_dedupe"
    )
    res_without_row = count_comparisons(
        con, {"a": "t_norow_a", "b": "t_norow_b"}, ["l.fn = r.fn", "l.k1 = r.k1"], link_type="link_and_dedupe"
    )
    assert [(r.pair_count, r.cumulative_pair_count) for r in res_with_row] == [(3, 3), (1, 3)]
    assert [(r.pair_count, r.cumulative_pair_count) for r in res_without_row] == [(3, 3), (1, 3)]


@st.composite
def _mb_records_strategy(
    draw: st.DrawFn,
) -> tuple[list[tuple[str, int, str | None, str | None]], int, int, MetaBlockingLinkType]:
    n = draw(st.integers(min_value=3, max_value=12))
    keys = ["k1", "k2", "k3", None, ""]
    srcs = ["s1", "s2"]
    rows = [
        (draw(st.sampled_from(srcs)), i + 1, draw(st.sampled_from(keys)), draw(st.sampled_from(keys))) for i in range(n)
    ]
    k = draw(st.integers(min_value=1, max_value=6))
    max_b = draw(st.integers(min_value=2, max_value=8))
    lt: MetaBlockingLinkType = draw(st.sampled_from(["dedupe_only", "link_and_dedupe", "link_only"]))
    return rows, k, max_b, lt


@given(spec=_mb_records_strategy())
@settings(max_examples=capped_examples(40), deadline=None)
def test_property_metablocking_subset_canonical_order_and_spillable_ast(
    spec: tuple[list[tuple[str, int, str | None, str | None]], int, int, MetaBlockingLinkType],
) -> None:
    """Property (W3-S3-06): ARCS RCNP subset of unpruned valid blocks, strict canonical pair ordering, and zero SELECT *."""
    rows, k, max_b, lt = spec
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE mb_p (src VARCHAR, uid BIGINT, b1 VARCHAR, b2 VARCHAR)")
        con.executemany("INSERT INTO mb_p VALUES (?, ?, ?, ?)", rows)

        res_single_arcs = prune_candidate_pairs_metablocking(
            con,
            "mb_p",
            ["b1", "b2"],
            unique_id_col="uid",
            mode="arcs_rcnp",
            k=k,
            max_block_size=max_b,
            output_table="s_arcs",
        )
        res_single_unpruned = prune_candidate_pairs_metablocking(
            con,
            "mb_p",
            ["b1", "b2"],
            unique_id_col="uid",
            mode="cbs_cnp",
            k=100,
            max_block_size=max_b,
            output_table="s_all",
        )
        _assert_spillable_no_star(res_single_arcs.sql)
        arcs_pairs = _fetch_pairs(con, res_single_arcs.output_table)
        all_pairs = set(_fetch_pairs(con, res_single_unpruned.output_table))
        assert set(arcs_pairs) <= all_pairs
        assert all(u < v for u, v in arcs_pairs)

        res_ms = prune_candidate_pairs_metablocking(
            con,
            "mb_p",
            ["b1", "b2"],
            unique_id_col="uid",
            source_dataset_col="src",
            link_type=lt,
            mode="arcs_rcnp",
            k=k,
            max_block_size=max_b,
            output_table="m_arcs",
        )
        _assert_spillable_no_star(res_ms.sql)
        ms_pairs = _fetch_ms_pairs(con, res_ms.output_table)
        for sl, ul, sr, ur in ms_pairs:
            if lt == "link_only":
                assert sl < sr
            elif lt == "dedupe_only":
                assert sl == sr
                assert ul < ur
            else:
                assert (sl, ul) < (sr, ur)
    finally:
        con.close()


def test_f073_arcs_link_only_uses_clean_clean_cross_source_cardinality() -> None:
    """Verify F-073: ARCS link_only uses n_A*n_B (and multi-source sum_{s<t} n_s*n_t) instead of n*(n-1)/2."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE mb_asym (src VARCHAR, uid BIGINT, blk VARCHAR)")
        # Anchor entity (a, 1) sits in:
        # - Block B1: 100 rows in src='a' x 1 row in src='b' -> true clean-clean pairs = 100 (ARCS = 0.01)
        #   (buggy n*(n-1)/2 = 101*100/2 = 5050 -> ARCS = 0.000198)
        # - Block B2: 20 rows in src='a' x 20 rows in src='b' -> true clean-clean pairs = 400 (ARCS = 0.0025)
        #   (buggy n*(n-1)/2 = 40*39/2 = 780 -> ARCS = 0.001282)
        rows_b1 = [("a", i, "B1") for i in range(1, 101)] + [("b", 1000, "B1")]
        rows_b2 = (
            [("a", 1, "B2")]
            + [("a", 200 + i, "B2") for i in range(1, 20)]
            + [("b", 2000 + j, "B2") for j in range(1, 21)]
        )
        con.executemany("INSERT INTO mb_asym VALUES (?, ?, ?)", rows_b1 + rows_b2)

        res = prune_candidate_pairs_metablocking(
            con,
            "mb_asym",
            ["blk"],
            unique_id_col="uid",
            source_dataset_col="src",
            link_type="link_only",
            mode="arcs_rcnp",
            k=1,
            max_block_size=400,
            output_table="mb_asym_out",
        )
        pairs = _fetch_ms_pairs(con, res.output_table)
        anchor_partners = [ur for sl, ul, sr, ur in pairs if sl == "a" and ul == 1 and sr == "b"]
        # With k=1, B1 (ARCS=0.01) MUST beat every B2 partner (ARCS=0.0025)
        assert anchor_partners == [1000]

        # 3-source clean-clean: (10x1x0 -> 10 pairs) beats (4x4x4 -> 48 pairs)
        con.execute("CREATE TABLE mb_3s (src VARCHAR, uid BIGINT, blk VARCHAR)")
        rows_3 = (
            [("a", i, "B_small") for i in range(1, 11)]
            + [("b", 500, "B_small")]
            + [("a", 1, "B_3way")]
            + [("a", 20 + i, "B_3way") for i in range(1, 4)]
            + [("b", 600 + i, "B_3way") for i in range(1, 5)]
            + [("c", 700 + i, "B_3way") for i in range(1, 5)]
        )
        con.executemany("INSERT INTO mb_3s VALUES (?, ?, ?)", rows_3)
        res3 = prune_candidate_pairs_metablocking(
            con,
            "mb_3s",
            ["blk"],
            unique_id_col="uid",
            source_dataset_col="src",
            link_type="link_only",
            mode="arcs_rcnp",
            k=1,
            max_block_size=400,
            output_table="mb_3s_out",
        )
        pairs3 = _fetch_ms_pairs(con, res3.output_table)
        assert [(sr, ur) for sl, ul, sr, ur in pairs3 if sl == "a" and ul == 1] == [("b", 500)]
    finally:
        con.close()


def test_compound_and_block_keys_prune_with_arcs_and_cbs(tmp_path: Path) -> None:
    """Verify compound AND equality rules map to composite ARCS/CBS keys with max_block_size and Parquet spill."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE cmp_recs (unique_id BIGINT, zip VARCHAR, yr BIGINT, sdx VARCHAR)")
        rows = [(1, "Z1", 2000, "S1"), (2, "Z1", 2000, "S1")] + [(10 + i, "Z_BIG", 1990, "S_OTHER") for i in range(4)]
        con.executemany("INSERT INTO cmp_recs VALUES (?, ?, ?, ?)", rows)
        rules = [
            {"id": "r1", "rule_sql": "(l.zip = r.zip AND (l.yr = r.yr))", "enabled": True},
            {"id": "r2", "rule_sql": "l.sdx = r.sdx", "enabled": True},
        ]
        legacy_cols, legacy_pass = split_metablocking_rules(con, "cmp_recs", rules)
        assert legacy_cols == ["sdx"]
        assert legacy_pass == ["(l.zip = r.zip AND (l.yr = r.yr))"]

        specs, passthrough = split_metablocking_rule_keys(con, "cmp_recs", rules)
        assert specs == [("yr", "zip"), "sdx"]
        assert passthrough == []
        cmp_sql = build_arcs_metablocking_sql("cmp_recs", specs)
        _assert_spillable_no_star(cmp_sql)
        assert 'CAST("sdx" AS VARCHAR) AS _b_key' in cmp_sql
        assert 'CONCAT(LENGTH(CAST("yr" AS VARCHAR))' in cmp_sql

        pq_out = tmp_path / "mb_cmp.parquet"
        res = prune_candidate_pairs_metablocking(
            con, "cmp_recs", specs, mode="arcs_rcnp", k=2, max_block_size=3, output_parquet=pq_out
        )
        assert res.pair_count == 1
        assert pq_out.is_file()
    finally:
        con.close()


def test_null_safe_eq_routes_to_exact_passthrough() -> None:
    """Verify IS NOT DISTINCT FROM (NullSafeEQ) is excluded from _plain_eq_column and routed to exact passthrough."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE ns_recs (unique_id BIGINT, zip VARCHAR, sdx VARCHAR)")
        rules = [
            {"id": "r_ns", "rule_sql": "l.zip IS NOT DISTINCT FROM r.zip", "enabled": True},
            {"id": "r_eq", "rule_sql": "l.sdx = r.sdx", "enabled": True},
        ]
        specs, passthrough = split_metablocking_rule_keys(con, "ns_recs", rules)
        assert specs == ["sdx"]
        assert passthrough == ["l.zip IS NOT DISTINCT FROM r.zip"]
    finally:
        con.close()


def test_pr43_04_arcs_rcnp_tie_breaking_avoids_low_id_sink_single_and_multisource() -> None:
    """PR43-04: Equal-weight blocks must not collapse ARCS RCNP onto lowest-ID {1..k} sink."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE s50 AS SELECT i AS unique_id, 'B' AS bk FROM range(1, 51) t(i)")
        res_s = prune_candidate_pairs_metablocking(con, "s50", ["bk"], mode="arcs_rcnp", k=5, max_block_size=400)
        pairs_s = _fetch_pairs(con, res_s.output_table)
        covered_s = {x for p in pairs_s for x in p}
        assert len(pairs_s) > 15
        assert any(u >= 7 or v >= 7 for u, v in pairs_s)
        assert len(covered_s) >= 45

        con.execute(
            "CREATE TABLE m50 AS "
            "SELECT 'a' AS src, i AS unique_id, 'B' AS bk FROM range(1, 51) t(i) "
            "UNION ALL "
            "SELECT 'b' AS src, i AS unique_id, 'B' AS bk FROM range(1, 51) t(i)"
        )
        res_m = prune_candidate_pairs_metablocking(
            con,
            "m50",
            ["bk"],
            source_dataset_col="src",
            link_type="link_only",
            mode="arcs_rcnp",
            k=5,
            max_block_size=400,
        )
        pairs_m = _fetch_ms_pairs(con, res_m.output_table)
        covered_a = {ul for sl, ul, _, _ in pairs_m if sl == "a"}
        covered_b = {ur for _, _, sr, ur in pairs_m if sr == "b"}
        assert len(pairs_m) > 25
        assert any(ul > 5 or ur > 5 for _, ul, _, ur in pairs_m)
        assert len(covered_a) >= 45
        assert len(covered_b) >= 45

        # Verify double-hashing breaks DuckDB hash(src, uid) XOR-linearity across matching cross-source UIDs
        for s_left, s_right in (("A", "B"), ("src_1", "src_2")):
            con.execute(
                f"CREATE OR REPLACE TABLE m50_same AS "
                f"SELECT '{s_left}' AS src, i AS unique_id, 'B' AS bk FROM range(1, 51) t(i) "
                f"UNION ALL "
                f"SELECT '{s_right}' AS src, i AS unique_id, 'B' AS bk FROM range(1, 51) t(i)"
            )
            res_same = prune_candidate_pairs_metablocking(
                con,
                "m50_same",
                ["bk"],
                source_dataset_col="src",
                link_type="link_only",
                mode="arcs_rcnp",
                k=5,
                max_block_size=400,
            )
            same_pairs = _fetch_ms_pairs(con, res_same.output_table)
            same_uid_cnt = sum(1 for _, ul, _, ur in same_pairs if ul == ur)
            assert 0 < same_uid_cnt < 50
    finally:
        con.close()


def test_pr43_59_metablocking_uncapped_block_size_and_adaptive_papadakis_k() -> None:
    """PR43-59: max_block_size=None retains >400-row blocks and k='auto' computes adaptive Papadakis k."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE big401 AS "
            "SELECT i AS unique_id, 'MEGA' AS b1, CAST(i % 200 AS VARCHAR) AS b2, CAST(i % 100 AS VARCHAR) AS b3 "
            "FROM range(1, 402) t(i)"
        )
        res_default = prune_candidate_pairs_metablocking(con, "big401", ["b1"], mode="arcs_rcnp", k=5)
        assert res_default.pair_count == 0

        res_uncapped = prune_candidate_pairs_metablocking(
            con, "big401", ["b1", "b2", "b3"], mode="arcs_rcnp", k="auto", max_block_size=None
        )
        _assert_spillable_no_star(res_uncapped.sql)
        assert res_uncapped.pair_count > 0
        pairs = _fetch_pairs(con, res_uncapped.output_table)
        assert all(u < v for u, v in pairs)
    finally:
        con.close()


def test_metablocking_non_interned_modes_multisource_divergence_and_rule_splitting() -> None:
    """Kill string-identity (Eq_Is) and multisource ARCS-vs-CBS mutants plus split_metablocking_rule_keys edge cases."""
    from fused_engine.blocking import has_array_explode_rules

    con = duckdb.connect(":memory:")
    try:
        # (a, 1) and (b, 10) share b_tight (size 2 -> ARCS=1.0, CBS=1).
        # (a, 1) and (b, 20) share b_loose1 and b_loose2 (size 4 each -> ARCS=0.5, CBS=2).
        # (b, 10) also shares b_x1 and b_x2 (size 3 each) with (a, 98)/(a, 99) -> ARCS=0.67 < 1.0, CBS=2 > 1.
        rows = [
            ("a", 1, "T1", "L1", "L2", None, None),
            ("b", 10, "T1", None, None, "X1", "X2"),
            ("b", 20, None, "L1", "L2", None, None),
            ("a", 2, None, "L1", "L2", None, None),
            ("b", 21, None, "L1", "L2", None, None),
            ("a", 98, None, None, None, "X1", "X2"),
            ("a", 99, None, None, None, "X1", "X2"),
        ]
        con.execute(
            "CREATE TABLE ms_div (src VARCHAR, unique_id BIGINT, b_tight VARCHAR, b_loose1 VARCHAR, b_loose2 VARCHAR, b_x1 VARCHAR, b_x2 VARCHAR)"
        )
        con.executemany("INSERT INTO ms_div VALUES (?, ?, ?, ?, ?, ?, ?)", rows)

        m_arcs: Any = "".join(["arcs", "_rcnp"])
        m_cbs: Any = "".join(["cbs", "_cnp"])
        lt_lo: Any = "".join(["link", "_only"])
        lt_ld: Any = "".join(["link_and", "_dedupe"])
        lt_dd: Any = "".join(["dedupe", "_only"])
        k_auto: Any = "".join(["au", "to"])

        res_arcs = prune_candidate_pairs_metablocking(
            con,
            "ms_div",
            ["b_tight", "b_loose1", "b_loose2", "b_x1", "b_x2"],
            source_dataset_col="src",
            link_type=lt_lo,
            mode=m_arcs,
            k=1,
            max_block_size=10,
        )
        res_cbs = prune_candidate_pairs_metablocking(
            con,
            "ms_div",
            ["b_tight", "b_loose1", "b_loose2", "b_x1", "b_x2"],
            source_dataset_col="src",
            link_type=lt_lo,
            mode=m_cbs,
            k=1,
            max_block_size=10,
        )
        assert [p for p in _fetch_ms_pairs(con, res_arcs.output_table) if p[:2] == ("a", 1)] == [("a", 1, "b", 10)]
        cbs_a1 = [p for p in _fetch_ms_pairs(con, res_cbs.output_table) if p[:2] == ("a", 1)]
        assert ("a", 1, "b", 20) in cbs_a1
        assert ("a", 1, "b", 10) not in cbs_a1

        res_ld_auto = prune_candidate_pairs_metablocking(
            con,
            "ms_div",
            ["b_tight", "b_loose1"],
            source_dataset_col="src",
            link_type=lt_ld,
            mode=m_arcs,
            k=k_auto,
            max_block_size=None,
        )
        ld_auto_pairs = _fetch_ms_pairs(con, res_ld_auto.output_table)
        assert ("a", 1, "b", 10) in ld_auto_pairs
        assert all((sl, ul) < (sr, ur) for sl, ul, sr, ur in ld_auto_pairs)

        res_dd = prune_candidate_pairs_metablocking(
            con, "ms_div", [("b_loose1",)], source_dataset_col="src", link_type=lt_dd, mode=m_cbs, k=2, max_block_size=4
        )
        assert _fetch_ms_pairs(con, res_dd.output_table) == [("a", 1, "a", 2), ("b", 20, "b", 21)]

        # Rule splitting edge cases: empty cols, literals, same-side, mismatched col names, duplicates, empty OR branch
        from types import SimpleNamespace

        empty_con = SimpleNamespace(execute=lambda _q: SimpleNamespace(fetchall=list))
        assert split_metablocking_rules(empty_con, "empty_cols_tbl", ["l.a = r.a"]) == ([], [])
        rules = [
            {"rule_sql": "l.b_tight = 'T1'", "enabled": True},
            {"rule_sql": "'T1' = r.b_tight", "enabled": True},
            {"rule_sql": "l.b_tight = l.b_tight", "enabled": True},
            {"rule_sql": "l.b_tight = r.b_loose1", "enabled": True},
            {"rule_sql": "l.no_col = r.no_col", "enabled": True},
            {"rule_sql": "l.b_tight = r.b_tight AND l.b_tight = r.b_tight", "enabled": True},
            {"rule_sql": "l.b_tight = r.b_tight", "enabled": True},
            {"rule_sql": "l.b_tight = r.b_tight", "enabled": False},
        ]
        specs, passthrough = split_metablocking_rule_keys(con, "ms_div", rules)
        assert specs == ["b_tight"]
        assert passthrough == [
            "l.b_tight = 'T1'",
            "'T1' = r.b_tight",
            "l.b_tight = l.b_tight",
            "l.b_tight = r.b_loose1",
            "l.no_col = r.no_col",
        ]
        assert (
            has_array_explode_rules([{"rule_sql": "l.a = r.a", "arrays_to_explode": ["a"], "enabled": False}]) is False
        )
        assert has_array_explode_rules([{"rule_sql": "l.a = r.a", "arrays_to_explode": [], "enabled": True}]) is False
        assert has_array_explode_rules([{"rule_sql": "l.a = r.a", "arrays_to_explode": ["a"], "enabled": True}]) is True
    finally:
        con.close()


def test_metablocking_validation_boundaries_and_dedupe_isolation() -> None:
    """Kill validation comparison, keyword-only, output_table length, dedupe _src isolation, and rule-splitting mutants."""
    from types import SimpleNamespace

    bad_calls: tuple[tuple[dict[str, Any], str], ...] = (
        ({"mode": "a"}, "Unsupported meta-blocking mode"),
        ({"mode": "zzz"}, "Unsupported meta-blocking mode"),
        ({"link_type": "zzz"}, "Unsupported link_type"),
    )
    for kwargs, match in bad_calls:
        with pytest.raises(ValueError, match=match):
            build_arcs_metablocking_sql("people", ["surname"], **kwargs)

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE mb_iso (src VARCHAR, unique_id BIGINT, blk VARCHAR, b1 VARCHAR, b2 VARCHAR)")
        con.executemany(
            "INSERT INTO mb_iso VALUES (?, ?, ?, ?, ?)",
            [
                ("a", 1, "X", "B1", "B2"),
                ("a", 2, "X", None, None),
                ("a", 3, None, "B1", "B2"),
                ("b", 10, "X", None, None),
                ("b", 20, "X", None, None),
            ],
        )
        res_kw = prune_candidate_pairs_metablocking(con=con, input_table="mb_iso", block_columns=["blk"])
        assert len(res_kw.output_table) == 17

        res_dd = prune_candidate_pairs_metablocking(
            con, "mb_iso", ["blk", "b1", "b2"], source_dataset_col="src", link_type="dedupe_only", mode="cbs_cnp", k=1
        )
        assert ("a", 1, "a", 3) in _fetch_ms_pairs(con, res_dd.output_table)

        specs, passthrough = split_metablocking_rule_keys(
            con,
            "mb_iso",
            [
                {"rule_sql": "l.blk = r.blk", "enabled": False},
                {"rule_sql": "((l.b1 = r.b1))", "enabled": True},
                {"rule_sql": "blk = r.blk", "enabled": True},
                {"rule_sql": "l.b1 = r.blk", "enabled": True},
            ],
        )
        assert specs == ["b1"]
        assert passthrough == ["blk = r.blk", "l.b1 = r.blk"]
    finally:
        con.close()

    mock_con = SimpleNamespace(execute=lambda _sql: SimpleNamespace(fetchall=list, fetchone=lambda: (None,)))
    res_none = prune_candidate_pairs_metablocking(mock_con, "mb_iso", ["blk"], output_table="mb_mock")
    assert res_none.pair_count == 0


def test_metablocking_internal_sql_builders_non_interned_enums() -> None:
    """Kill non-interned enum-identity and keyword-only mutants in internal metablocking SQL builders."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE mb_s (unique_id BIGINT, b VARCHAR)")
        lo: Any = "".join(["link", "_only"])
        dd: Any = "".join(["dedupe", "_only"])
        m_arcs: Any = "".join(["arcs", "_rcnp"])
        m_cbs: Any = "".join(["cbs", "_cnp"])
        k_auto: Any = "".join(["au", "to"])

        assert mb_mod._mb_pair_order_pred(lo, "l", "r", "src", "uid") == "l.src < r.src"
        assert "l.src = r.src" in mb_mod._mb_pair_order_pred(dd, "l", "r", "src", "uid")

        s_arcs = mb_mod._build_single_source_mb_cte(
            "mb_s", "unique_id", [('"b"',)], valid_mode=m_arcs, k=k_auto, max_block_size=10
        )
        s_cbs = mb_mod._build_single_source_mb_cte(
            "mb_s", "unique_id", [('"b"',)], valid_mode=m_cbs, k=3, max_block_size=None
        )
        assert "_mb_k_param" in s_arcs
        assert "HAVING COUNT(*) = 2" in s_arcs
        assert "COUNT(*) AS arcs" in s_cbs
        assert "SELECT DISTINCT unique_id_l" in s_cbs

        assert "_mb_src_cnts" in mb_mod._multisource_valid_blocks_cte(lo, "_b_rule, _b_key", 10)
        m_a_sql = mb_mod._build_multisource_mb_cte(
            "mb_s", "unique_id", "src", [('"b"',)], valid_mode=m_arcs, valid_lt=dd, k=k_auto, max_block_size=10
        )
        m_c_sql = mb_mod._build_multisource_mb_cte(
            "mb_s", "unique_id", "src", [('"b"',)], valid_mode=m_cbs, valid_lt=lo, k=3, max_block_size=None
        )
        assert "b._src = v._src" in m_a_sql
        assert "_mb_scored" in m_a_sql
        assert "COUNT(*) AS arcs" in m_c_sql
        assert mb_mod._collect_rule_keys(con, "mb_s", ["l.b = r.b"], allow_compound=False) == (["b"], [])
    finally:
        con.close()
