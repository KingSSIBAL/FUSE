"""Unit tests for fused_engine.sqlutil SQL guards, identifiers, caching, and metadata helpers."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tenacity

from fused_engine import sqlutil as su


def test_explain_prefix_trivia_and_analyze_variants() -> None:
    """Verify explain_prefix handles leading trivia, nested comments, ANALYZE, and non-matching prefixes."""
    assert su.explain_prefix("SELECT 1") is None
    assert su.explain_prefix("EXPLAIN") is None
    assert su.explain_prefix("EXPLAIN   ") is None
    assert su.explain_prefix("EXPLAIN_FOO SELECT 1") is None
    assert su.explain_prefix("EXPLAIN ANALYZE   ") is None
    assert su.explain_prefix("  -- note\n/* a /* b */ c */ explain select 1") == 36
    assert su.explain_prefix("EXPLAIN /* c */ ANALYZE /* c2 */ SELECT 1") == 33
    assert su.explain_prefix("EXPLAIN ANALYZE_X SELECT 1") == 8
    assert su.explain_prefix("/* unclosed comment") is None


def test_identifier_escaping_unquoting_and_sql_literals() -> None:
    """Verify unquote_identifier, canonical_source_name, escape_identifier, and sql_str."""
    assert su.unquote_identifier("  plain  ") == "plain"
    assert su.unquote_identifier('"a""b"') == 'a"b'
    assert su.unquote_identifier("`a``b`") == "a`b"
    assert su.unquote_identifier("[col]") == "col"
    assert su.unquote_identifier('"mismatched') == '"mismatched'
    assert su.unquote_identifier("x") == "x"
    assert su.unquote_identifier(123) == ""  # type: ignore[arg-type]

    assert su.canonical_source_name('"norm_src_people"') == "people"
    assert su.canonical_source_name("src_orders") == "orders"
    assert su.canonical_source_name("norm_orders") == "orders"
    assert su.canonical_source_name("src_src_people") == "people"
    assert su.canonical_source_name("src_norm_orders") == "orders"
    assert su.canonical_source_name("norm_norm_orders") == "orders"
    assert su.canonical_source_name("input_orders") == "orders"
    assert su.canonical_source_name("NORM_SRC_input_People") == "People"
    assert su.canonical_source_name("NORM_SRC_People") == "People"
    assert su.canonical_source_name("NORM_SRC_People", lower=True) == "people"
    with duckdb.connect(":memory:") as con:
        for sample, expected in (
            ("people", "people"),
            ("src_people", "people"),
            ("norm_people", "people"),
            ("norm_src_people", "people"),
            ("src_src_people", "people"),
            ("src_norm_orders", "orders"),
            ("norm_norm_orders", "orders"),
            ("input_orders", "orders"),
            ("NORM_SRC_input_People", "people"),
            ("NORM_SRC_People", "people"),
            ("", "default"),
            ("   ", "default"),
            ("src_", "default"),
        ):
            sql_res = con.execute(f"SELECT {su.canon_src_sql(su.sql_str(sample))}").fetchone()
            assert sql_res == (expected,)
            assert (su.canonical_source_name(sample, lower=True) or "default") == expected
        assert con.execute(f"SELECT {su.canon_src_sql('NULL')}").fetchone() == ("default",)
        assert con.execute(f"SELECT {su.canon_src_sql(su.sql_str('default'))}").fetchone() == ("default",)
        assert con.execute(f"SELECT {su.canon_src_sql(su.sql_str('SRC_sa'), {'sa': 'Sales_A'})}").fetchone() == (
            "sales_a",
        )
        assert con.execute(
            f"SELECT {su.canon_src_sql(su.sql_str('SRC_sa'), {'sa': 'Sales_A'}, lower=False, default_empty=None)}"
        ).fetchone() == ("Sales_A",)
        assert con.execute(f"SELECT {su.canon_src_sql('NULL', default_empty=None)}").fetchone() == (None,)
    assert su.canonical_source_name(None) == ""
    assert su.canonical_source_name(42) == "42"

    assert su.escape_identifier('u"c') == '"u""c"'
    assert su.escape_identifier("  valid_col  ") == '"valid_col"'
    with pytest.raises(TypeError, match="Identifier must be a string"):
        su.escape_identifier(42)  # type: ignore[arg-type]
    for bad in ("", "   ", '""', "bad\x00id"):
        with pytest.raises(ValueError, match="Invalid SQL identifier"):
            su.escape_identifier(bad)

    assert su.sql_str(None) == "NULL"
    assert su.sql_str("O'Connor") == "'O''Connor'"
    assert su.sql_str(Path("dir/file.parquet")) == "'dir/file.parquet'"
    with pytest.raises(ValueError, match="NUL"):
        su.sql_str("abc\x00def")


def test_qualify_uid_sql_executes_all_prefix_branches() -> None:
    """Verify canon_src_sql and qualify_uid_sql handle blank, prefixed, and raw unique IDs in DuckDB."""
    con = duckdb.connect(":memory:")
    try:
        q_uid = su.qualify_uid_sql("uid", "src")
        c_src = su.canon_src_sql("src")
        rows = con.execute(
            f"""
            SELECT {c_src}, {q_uid}
            FROM (VALUES
                (10, NULL),
                (11, '   '),
                (12, 'src_people'),
                (13, 'norm_people'),
                (17, 'norm_src_people'),
                (18, 'SRC_people')
            ) AS t(uid, src)
            UNION ALL
            SELECT {c_src}, {q_uid}
            FROM (VALUES
                ('people:14', 'people'),
                ('src_people:15', 'src_people'),
                ('norm_people:16', 'norm_people'),
                ('norm_src_people:19', 'norm_src_people'),
                ('SRC_people:20', 'SRC_people'),
                ('urn:21', 'NORM_SRC_people')
            ) AS s(uid, src)
            """
        ).fetchall()
        assert rows == [
            ("default", "10"),
            ("default", "11"),
            ("people", "people:12"),
            ("people", "people:13"),
            ("people", "people:17"),
            ("people", "people:18"),
            ("people", "people:14"),
            ("people", "people:15"),
            ("people", "people:16"),
            ("people", "people:19"),
            ("people", "people:20"),
            ("people", "people:urn:21"),
        ]
    finally:
        con.close()


def test_canon_src_sql_single_source_of_truth_parity() -> None:
    """Verify F-016: sqlutil, splink_layer.predict, and cluster all share one canonical canon_src_sql implementation."""
    from fused_engine.cluster import incremental_common as ic
    from fused_engine.splink_layer import predict as sp

    assert sp.canon_src_sql is su.canon_src_sql
    assert not hasattr(ic, "_canon_src_sql")
    src_map = {"sa": "Sales_A", "sb": "Sales_B"}
    with duckdb.connect(":memory:") as con:
        q_uid = ic._qualify_uid_sql("uid", "src", src_map)
        q_uid_low = ic._qualify_uid_sql("uid", "src", src_map, lower_pfx=True)
        c_default = su.canon_src_sql("src", src_map)
        rows = con.execute(
            f"""
            SELECT {c_default}, {q_uid}, {q_uid_low}
            FROM (VALUES
                ('1', 'input_src_sa'),
                ('2', 'NORM_SRC_sb'),
                ('3', '  '),
                ('4', NULL),
                ('input_sa:5', 'SRC_sa')
            ) AS t(uid, src)
            """
        ).fetchall()
        assert rows == [
            ("sales_a", "Sales_A:1", "sales_a:1"),
            ("sales_b", "Sales_B:2", "sales_b:2"),
            ("default", "3", "3"),
            ("default", "4", "4"),
            ("sales_a", "Sales_A:5", "sales_a:5"),
        ]
        # Verify canonical_pair_id_sql uses the exact same canonicalization for input_/norm_/src_ prefixes
        pid1 = con.execute(
            f"SELECT {sp.canonical_pair_id_sql(su.sql_str('INPUT_SRC_People'), '1', 'NULL', '2')}"
        ).fetchone()
        pid2 = con.execute(
            f"SELECT {sp.canonical_pair_id_sql(su.sql_str('norm_people'), '1', su.sql_str('default'), '2')}"
        ).fetchone()
        assert pid1 == pid2


def test_is_valid_parquet_and_resolve_resources_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify is_valid_parquet filtering and resolve_resources_dir env/tree/executable fallbacks."""
    assert su.is_valid_parquet("data.parquet") is True
    assert su.is_valid_parquet(tmp_path / "chunk_01.parquet") is True
    assert su.is_valid_parquet("data.tmp_1234.parquet") is False
    assert su.is_valid_parquet("data.tmp.parquet") is False
    assert su.is_valid_parquet("data.part.parquet") is False
    assert su.is_valid_parquet("data.csv") is False

    custom_res = tmp_path / "custom_res"
    monkeypatch.setenv("FUSE_RESOURCES_DIR", str(custom_res))
    assert su.resolve_resources_dir() == custom_res

    monkeypatch.delenv("FUSE_RESOURCES_DIR", raising=False)
    assert su.resolve_resources_dir().name == "resources"

    fake_pkg = tmp_path / "a" / "b" / "c" / "d" / "sqlutil.py"
    fake_pkg.parent.mkdir(parents=True)
    fake_exe_dir = tmp_path / "exe_bin"
    (fake_exe_dir / "resources").mkdir(parents=True)
    monkeypatch.setattr(su, "__file__", str(fake_pkg))
    monkeypatch.setattr(sys, "executable", str(fake_exe_dir / "python.exe"))
    assert su.resolve_resources_dir() == (fake_exe_dir / "resources").resolve()

    monkeypatch.setattr(sys, "executable", "")
    assert su.resolve_resources_dir() == fake_pkg.resolve().parents[3] / "resources"


def test_replace_atomic_and_copy_parquet_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify replace_atomic retry/parent creation and copy_parquet_atomic write, fallback count, and cleanup."""
    src = tmp_path / "src.txt"
    dst = tmp_path / "nested" / "dst.txt"
    src.write_text("payload", encoding="utf-8")

    attempts = {"n": 0}
    orig_replace = Path.replace

    def _flaky_replace(self: Path, target: Path) -> Path:
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise PermissionError("locked")
        return orig_replace(self, target)

    monkeypatch.setattr(su.replace_atomic.retry, "wait", tenacity.wait_none())
    monkeypatch.setattr(Path, "replace", _flaky_replace)
    su.replace_atomic(src, dst)
    assert attempts["n"] == 2
    assert dst.read_text(encoding="utf-8") == "payload"

    con = duckdb.connect(":memory:")
    try:
        out_pq = tmp_path / "out" / "rows.parquet"
        cnt = su.copy_parquet_atomic(con, "SELECT 1 AS id UNION ALL SELECT 2", out_pq)
        assert cnt == 2
        assert pq.read_metadata(out_pq).num_rows == 2

        monkeypatch.setattr(pq, "read_metadata", lambda _p: (_ for _ in ()).throw(RuntimeError("meta fail")))
        cnt_fb = su.copy_parquet_atomic(con, "SELECT 10 AS id UNION ALL SELECT 20 UNION ALL SELECT 30", out_pq)
        assert cnt_fb == 3

        monkeypatch.setattr(su, "replace_atomic", lambda *_a: (_ for _ in ()).throw(OSError("swap fail")))
        fail_pq = tmp_path / "out" / "failed.parquet"
        with pytest.raises(OSError, match="swap fail"):
            su.copy_parquet_atomic(con, "SELECT 1 AS id", fail_pq)
        assert list((tmp_path / "out").glob("*.tmp_*.parquet")) == []
    finally:
        con.close()


def test_drop_rel_table_exists_describe_project_and_tf_cache(tmp_path: Path) -> None:
    """Verify drop_rel, table_exists, describe_cols, project_select_sql, and invalidate_tf_cache."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE items (id INT, label VARCHAR); INSERT INTO items VALUES (1, 'a')")
        con.execute("CREATE VIEW items_v AS SELECT id, label FROM items")
        con.execute("CREATE TABLE tf_name (name VARCHAR, tf_name DOUBLE)")
        con.execute("CREATE TABLE tf_keep_extra (name VARCHAR, tf_keep_extra DOUBLE, extra INT)")
        con.execute("CREATE TABLE tf_keep_mismatch (name VARCHAR, other DOUBLE)")

        assert su.table_exists(con, "items") is True
        assert su.table_exists(con, '"items_v"') is True
        assert su.table_exists(con, "missing_tbl") is False
        assert (
            su.table_exists(SimpleNamespace(execute=lambda *_a: (_ for _ in ()).throw(RuntimeError("boom"))), "items")
            is False
        )

        assert su.describe_cols(con, "items") == ["id", "label"]
        assert su.describe_cols(con, "(SELECT 1 AS x, 2 AS y)", is_table=False) == ["x", "y"]
        assert su.project_select_sql(con, "items") == 'SELECT "id", "label" FROM "items"'
        assert su.project_select_sql(con, "items", alias="i") == 'SELECT "i"."id", "i"."label" FROM "items" AS "i"'
        assert su.project_select_sql(con, "(SELECT 1 AS x)", is_table=False) == 'SELECT "x" FROM (SELECT 1 AS x)'

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        tf_pq = cache_dir / "tf_name.parquet"
        other_pq = cache_dir / "norm_items.parquet"
        tf_pq.write_bytes(b"tf")
        other_pq.write_bytes(b"keep")

        su.invalidate_tf_cache(con, cache_dir)
        assert su.table_exists(con, "tf_name") is False
        assert su.table_exists(con, "tf_keep_extra") is True
        assert su.table_exists(con, "tf_keep_mismatch") is True
        assert not tf_pq.exists()
        assert other_pq.exists()

        su.drop_rel(con, None)
        su.drop_rel(con, "items_v")
        su.drop_rel(SimpleNamespace(_cursor=con), "items")
        assert su.table_exists(con, "items") is False
        assert su.table_exists(con, "items_v") is False
    finally:
        con.close()


def test_count_table_rows_cache_and_fallback() -> None:
    """Verify count_table_rows consults/updates store cache and skips _fuse temp tables."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE people (id INT); INSERT INTO people VALUES (1), (2), (3)")
        con.execute("CREATE TEMP TABLE _fuse_tmp (id INT); INSERT INTO _fuse_tmp VALUES (9)")

        cache: dict[str, int] = {"people_alias": 99, "neg_key": -1}
        store = MagicMock()
        store.get_table_count.side_effect = cache.get

        assert su.count_table_rows(con, "people", store, "neg_key", "people_alias") == 99
        store.update_table_count.assert_not_called()

        cache.clear()
        assert su.count_table_rows(con, "people", store) == 3
        store.update_table_count.assert_called_once_with("people", 3)

        assert su.count_table_rows(con, "_fuse_tmp", store) == 1
        assert store.update_table_count.call_count == 1

        failing_store = MagicMock()
        failing_store.get_table_count.return_value = None
        failing_store.update_table_count.side_effect = RuntimeError("sqlite busy")
        assert su.count_table_rows(con, "people", failing_store) == 3
    finally:
        con.close()


def test_link_modes_column_mappings_and_format_mapped_select_cols() -> None:
    """Verify normalize_link_mode, resolve_link_type, resolve_source_column_mapping, and format_mapped_select_cols."""
    assert su.normalize_link_mode(None) == "dedupe_only"
    assert su.normalize_link_mode("  ", default="link_only") == "link_only"
    assert su.normalize_link_mode("LINK_DEDUPE") == "link_and_dedupe"
    assert su.normalize_link_mode("link_only") == "link_only"
    assert su.canonical_link_type("dedupe") == "dedupe_only"
    assert su.canonical_link_type("link") == "link_only"
    assert su.canonical_link_type("link_dedupe") == "link_and_dedupe"

    assert su.resolve_link_type({"link_mode": "link_only"}, 1) == "dedupe_only"
    assert su.resolve_link_type({"link_mode": "dedupe"}, 2) == "dedupe_only"
    assert su.resolve_link_type({"link_mode": "link"}, 2) == "link_only"
    assert su.resolve_link_type({"link_mode": "link_dedupe"}, 2) == "link_and_dedupe"
    assert su.resolve_link_type(None, 2) == "dedupe_only"

    assert su.resolve_source_column_mapping([], "a", ["id"]) == {}
    assert su.resolve_source_column_mapping([{"name": "a"}], "", ["id"]) == {}

    sources = [
        {
            "name": "primary",
            "mapping": {
                "raw_id": "unique_id",
                "fname": "first_name",
                "same": "same",
                "only_p": "unique_p",
                "bad": None,
            },
        },
        {
            "name": "secondary",
            "columns": ["sec_id", "given_name", "unique_p"],
            "mapping": {"given_name": "first_name", "sec_id": "unique_id", "keep_same": "keep_same", "bad_k": None},
        },
    ]
    p_map = su.resolve_source_column_mapping(sources, "src_primary", ["raw_id", "fname", "same", "only_p"])
    assert p_map == {"raw_id": "unique_id", "fname": "first_name"}

    s_map = su.resolve_source_column_mapping(
        sources, "norm_secondary", ["sec_id", "given_name", "first_name", "unique_p"]
    )
    assert s_map == {"sec_id": "unique_id", "given_name": "first_name", "unique_p": "only_p"}

    single_src = [{"name": "solo", "mapping": {"a": "b", "c": "c"}}]
    assert su.resolve_source_column_mapping(single_src, "solo", ["a", "c"]) == {"a": "b"}

    cols = su.format_mapped_select_cols(
        ["raw_id", "unique_id", "fname", "first_name", "extra", ""],
        {"raw_id": "unique_id", "fname": "first_name", "dup": "first_name"},
    )
    assert cols == ['"raw_id" AS "unique_id"', '"fname" AS "first_name"', '"extra"']


def test_register_sql_macros_and_resolve_input_tables() -> None:
    """Verify token_sort/initcap SQL macros and resolve_input_tables priority, discovery, dedupe, and mixed norm fallback."""
    con = duckdb.connect(":memory:")
    try:
        su.register_sql_macros(con)
        assert con.execute(
            "SELECT token_sort(NULL), token_sort('   '), token_sort('  zeta   alpha  beta ')"
        ).fetchone() == (None, "", "alpha beta zeta")
        assert con.execute("SELECT initcap(NULL), initcap(''), initcap('jOHN dOE')").fetchone() == (
            None,
            "",
            "John Doe",
        )

        con.execute("CREATE TABLE src_a (id INT, name VARCHAR); INSERT INTO src_a VALUES (1, 'A')")
        con.execute("CREATE TABLE norm_a (id INT, name VARCHAR); INSERT INTO norm_a VALUES (1, 'A_NORM')")
        con.execute("CREATE TABLE src_b (id INT, name VARCHAR); INSERT INTO src_b VALUES (2, 'B')")
        con.execute("CREATE TABLE clusters_v1 (cluster_id VARCHAR)")
        con.execute("CREATE TABLE __internal (x INT)")

        assert su.resolve_input_tables(con) == {"a": "norm_a"}
        assert su.resolve_input_tables(con, {"link_mode": "link_only"}) == {"a": "src_a", "b": "src_b"}
        cfg_link = {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}
        assert su.resolve_input_tables(con, cfg_link) == {"a": "src_a", "b": "src_b"}

        con.execute("CREATE TABLE norm_b (id INT, name VARCHAR); INSERT INTO norm_b VALUES (2, 'B_NORM')")
        assert su.resolve_input_tables(con, cfg_link) == {"a": "norm_a", "b": "norm_b"}

        cfg_dedupe = {"link_mode": "dedupe_only", "sources": [{"name": "a"}, {"name": "b"}]}
        assert su.resolve_input_tables(con, cfg_dedupe) == {"a": "norm_a"}

        cfg_inc = {"link_mode": "dedupe_only", "sources": [{"name": "a"}, {"name": "b", "incremental_delta": True}]}
        assert su.resolve_input_tables(con, cfg_inc) == {"a": "_fuse_dedupe_all"}
        assert con.execute('SELECT COUNT(*) FROM "_fuse_dedupe_all"').fetchone() == (2,)

        cfg_skip = {**cfg_inc, "_skip_delta_union": True}
        assert su.resolve_input_tables(con, cfg_skip) == {"a": "norm_a"}
    finally:
        con.close()


def test_resolve_pair_id_col_and_unique_id_col() -> None:
    """Verify resolve_pair_id_col priority tiers and resolve_unique_id_col config/schema resolution."""
    assert su.resolve_pair_id_col(["custom_l", "unique_id_l", "unique_id_r"], "l", preferred_uid="custom") == "custom_l"
    assert su.resolve_pair_id_col(["id_r", "unique_id_r"], "r") == "unique_id_r"
    assert (
        su.resolve_pair_id_col(["tf_name_l", "tf_name_r", "cust_id_l", "cust_id_r", "pk_l", "pk_r"], "l") == "cust_id_l"
    )
    assert su.resolve_pair_id_col(["source_dataset_l", "source_dataset_r", "pk_l", "pk_r"], "r") == "pk_r"
    assert su.resolve_pair_id_col(["join_key_l", "join_key_r", "foo_l", "foo_r"], "l") == "join_key_l"
    assert su.resolve_pair_id_col(["alpha_l", "alpha_r"], "r") == "alpha_r"
    assert su.resolve_pair_id_col(["only_one_side_l"], "l", default="fallback_l") == "fallback_l"

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE src_users (row_num INT, cust_id VARCHAR, id INT, unique_id INT)")
        con.execute("CREATE TABLE src_other (first_col INT, id INT)")
        con.execute("CREATE TABLE src_raw (first_col INT)")

        cfg = {
            "unique_id_column_name": "id",
            "sources": [{"name": "users", "alias": "u_alias", "unique_id_col": "cust_id"}, {"name": "other"}],
        }
        assert su.resolve_unique_id_col(con, "src_users", cfg) == "cust_id"
        assert su.resolve_unique_id_col(con, "src_users", cfg, source_name="u_alias") == "cust_id"
        assert su.resolve_unique_id_col(con, "src_other", cfg) == "id"
        assert su.resolve_unique_id_col(con, "src_users") == "unique_id"
        assert su.resolve_unique_id_col(con, "src_raw") == "first_col"
        assert su.resolve_unique_id_col(con, "missing_tbl", {"unique_id_column_name": "global_uid"}) == "global_uid"
        assert su.resolve_unique_id_col(con, "missing_tbl") == "unique_id"

        shared_cfg = {"sources": [{"name": "a", "unique_id_col": "cust_id"}, {"name": "b", "unique_id_col": "cust_id"}]}
        assert su.resolve_unique_id_col(con, "src_users", shared_cfg, source_name="unlisted") == "cust_id"
    finally:
        con.close()


def test_resolve_active_clusters_table_and_readonly_sql_guards() -> None:
    """Verify resolve_active_clusters_table ordering and validate_read_only_sql / validate_where_clause rejection paths."""
    con = duckdb.connect(":memory:")
    try:
        assert su.resolve_active_clusters_table(con) is None
        con.execute(
            "CREATE TABLE clusters_v2 (id INT); CREATE TABLE clusters_v10 (id INT); CREATE TABLE custom_cl (id INT)"
        )
        assert su.resolve_active_clusters_table(con) == "clusters_v10"
        assert su.resolve_active_clusters_table(con, "custom_cl") == "custom_cl"
        assert su.resolve_active_clusters_table(con, "   ") == "clusters_v10"
        con.execute("CREATE TABLE clusters (id INT)")
        assert su.resolve_active_clusters_table(con) == "clusters"
    finally:
        con.close()

    for ok_sql in (
        "SELECT 1",
        "EXPLAIN ANALYZE SELECT 1",
        "WITH c AS (VALUES (1)) SELECT * FROM c",
        "DESCRIBE (SELECT 1)",
        "SUMMARIZE (SELECT 1)",
        r"SELECT e'a\'b' FROM t WHERE col_e = 'x'",
    ):
        assert su.validate_read_only_sql(ok_sql) is not None

    for bad_sql in (
        "",
        "   ;  ",
        123,
        "EXPLAIN",
        "SELECT 1; DROP TABLE t",
        "SET threads=1",
        "CALL checkpoint()",
        "LOAD httpfs",
        "SELECT * FROM 'secret.parquet'",
        "SELECT * FROM folder.sub/tbl",
        'SELECT * FROM "a.b"',
        "SELECT * FROM table",
        "SELECT table FROM t",
        "WITH c AS (DROP TABLE t) SELECT * FROM c",
        "DESCRIBE 'x.parquet'",
        "SELECT read_parquet('x.parquet')",
        "SELECT 'unterminated",
        'SELECT "unterminated',
        "SELECT $t$unterminated",
        "SELECT 1 /* unclosed",
        "SELECT 1\x00",
        "SELECT ( FROM",
    ):
        with pytest.raises(su.ReadOnlySQLViolationError):
            su.validate_read_only_sql(bad_sql)  # type: ignore[arg-type]

    su.validate_where_clause("a = 1 AND b = $tag$; --$tag$")
    for bad_where in ("", 99, "1=1; SELECT 2", "1=1 -- trailing", "1=1 ORDER BY a", "1=1 LIMIT 5"):
        with pytest.raises(su.ReadOnlySQLViolationError):
            su.validate_where_clause(bad_where)  # type: ignore[arg-type]


def test_fetch_arrow_page_intervals_decimals_and_cursor_fallback() -> None:
    """Verify fetch_arrow_page handles empty queries, params, DECIMAL/HUGEINT/INTERVAL formatting, and non-Arrow fallback."""
    with pytest.raises(ValueError, match="Query cannot be empty"):
        su.fetch_arrow_page(MagicMock(), "   ")

    con = duckdb.connect(":memory:")
    try:
        cols, rows = su.fetch_arrow_page(
            con,
            "SELECT ?::INT AS p, 42::DECIMAL(18,0) AS d0, 12.50::DECIMAL(18,2) AS d2, "
            "12345678901234567890123456789::DECIMAL(38,0) AS big_d, "
            "INTERVAL 1 YEAR + INTERVAL 2 MONTH + INTERVAL 1 DAY + INTERVAL 3 SECOND + INTERVAL 500 MILLISECOND AS iv1, "
            "INTERVAL 0 SECOND AS iv0, -(INTERVAL 2 DAY + INTERVAL 1 HOUR) AS iv_neg, NULL::INTERVAL AS iv_null",
            [7],
        )
        assert cols == ["p", "d0", "d2", "big_d", "iv1", "iv0", "iv_neg", "iv_null"]
        assert rows == [
            {
                "p": 7,
                "d0": 42,
                "d2": 12.5,
                "big_d": "12345678901234567890123456789",
                "iv1": "1 year 2 months 1 day 00:00:03.5",
                "iv0": "00:00:00",
                "iv_neg": "-2 days -01:00:00",
                "iv_null": None,
            }
        ]
    finally:
        con.close()

    plain_res = SimpleNamespace(fetchall=lambda: [(1, "x")])
    plain_cur = SimpleNamespace(description=[("id",), ("name",)], execute=lambda *_a: plain_res)
    fb_cols, fb_rows = su.fetch_arrow_page(plain_cur, "SELECT id, name FROM t")
    assert fb_cols == ["id", "name"]
    assert fb_rows == [{"id": 1, "name": "x"}]


def test_seeds_provenance_or_split_and_arrays_to_explode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify resolve_project_seed, apply_deterministic_seed, build_uk_rap_provenance, split_top_level_or_rules, and validate_arrays_to_explode."""
    assert su.resolve_project_seed() == 42
    assert su.resolve_project_seed({"seed": -17}, step_offset=5) == 22
    assert su.resolve_project_seed({"seed": True}, override_seed=False, step_offset="bad") == 42
    assert su.resolve_project_seed(override_seed=2_147_483_640, step_offset=100) == 2_147_483_647

    con = duckdb.connect(":memory:")
    try:
        assert su.apply_deterministic_seed(con, -9) == 9
    finally:
        con.close()

    p1 = su.build_uk_rap_provenance({"seed": 42, "active_model_version": "v1", "calibration": {"a": 1}})
    p2 = su.build_uk_rap_provenance({"seed": 42, "active_model_version": "v2", "calibration": {"a": 2}})
    assert p1["standard"] == "GUILD / UK-RAP-AQUA"
    assert p1["duckdb_version"] == duckdb.__version__
    assert p1["settings_hash16"] == p2["settings_hash16"]
    with monkeypatch.context() as mp:
        mp.setattr(duckdb, "__version__", "9.9.9-live")
        assert su.build_uk_rap_provenance({"seed": 42})["duckdb_version"] == "9.9.9-live"
    assert len(p1["settings_hash16"]) == 16

    assert su.split_top_level_or_rules("") == []
    assert su.split_top_level_or_rules(123) == []  # type: ignore[arg-type]
    assert su.split_top_level_or_rules("((l.a = r.a) OR (l.b = r.b));") == ["l.a = r.a", "l.b = r.b"]
    assert su.split_top_level_or_rules("l.a = r.a AND l.b = r.b") == ["l.a = r.a AND l.b = r.b"]
    assert su.split_top_level_or_rules("((unclosed") == ["((unclosed"]

    assert su.validate_arrays_to_explode(None) is None
    assert su.validate_arrays_to_explode(["emails", '"my col"', "emails", "select"]) == [
        "emails",
        '"my col"',
        '"select"',
    ]
    for bad_list in ("emails", 123):
        with pytest.raises(ValueError, match="must be a list"):
            su.validate_arrays_to_explode(bad_list)
    for bad_item in ([""], [123], ["a;b"], ["a--b"], ["read_parquet(x)"], ["a(b)"], ['""']):
        with pytest.raises(ValueError, match="arrays_to_explode"):
            su.validate_arrays_to_explode(bad_item)


def test_sqlutil_edge_cases_and_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SQL quote masking edge cases, secondary forward mappings, norm fallback, and empty projection guard."""
    import random

    for ok_sql in (
        "SELECT 'a''b', \"c\"\"d\", E'x\\\\\\'y', date'2024-01-01' FROM t",
        "SELECT 'ok' -- inline\nFROM t",
        "SELECT $1",
        "DESCRIBE tbl_only",
        "SHOW TABLES",
        "SELECT 1 UNION ALL SELECT 2",
        "SELECT 1 INTERSECT SELECT 1",
        "SELECT 1 EXCEPT SELECT 2",
    ):
        assert su.validate_read_only_sql(ok_sql) is not None

    for bad_sql in (
        "SELECT * FROM a.b.csv.gz",
        'SELECT * FROM "read_parquet"(1)',
        "SELECT getenv('X')",
        "SELECT 1 INTO out_t",
        "MERGE INTO a USING b ON a.id=b.id WHEN MATCHED THEN DELETE",
        r"SELECT date'2024-01-01\'; DROP TABLE t'",
    ):
        with pytest.raises(su.ReadOnlySQLViolationError):
            su.validate_read_only_sql(bad_sql)

    sources = [
        {"name": "p", "mapping": {"a": "p_only_target"}},
        {"name": "s", "columns": ["other_col"], "mapping": {"raw_x": "canon_x", "same": "same"}},
    ]
    assert su.resolve_source_column_mapping(sources, "p", ["a"]) == {"a": "p_only_target"}
    assert su.resolve_source_column_mapping(sources, "s", ["raw_x", "same"]) == {"raw_x": "canon_x"}
    assert su.resolve_source_column_mapping("bad", "p", ["a"]) == {}

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE norm_only (id INT); CREATE TABLE src_two (id INT)")
        assert su.resolve_input_tables(
            con, {"link_mode": "link_only", "sources": [{"name": "only"}, {"name": "two"}]}
        ) == {"only": "norm_only", "two": "src_two"}
        assert su.resolve_input_tables(
            con,
            {"link_mode": "dedupe_only", "sources": [{"name": "only"}, {"name": "missing", "incremental_delta": True}]},
        ) == {"only": "norm_only"}

        diff_uid_cfg = {
            "unique_id_column_name": "id",
            "sources": [{"name": "a", "unique_id_col": "u1"}, {"name": "b", "unique_id_col": "u2"}],
        }
        con.execute("CREATE TABLE src_z (id INT, u1 INT, u2 INT)")
        assert su.resolve_unique_id_col(con, "src_z", diff_uid_cfg, source_name="other") == "id"

        monkeypatch.setattr(su, "describe_cols", lambda *_a, **_kw: [])
        with pytest.raises(ValueError, match="no columns"):
            su.project_select_sql(con, "src_z")

        _, rows = su.fetch_arrow_page(con, "SELECT INTERVAL 2 YEAR + INTERVAL 1 MONTH + INTERVAL 2 DAY AS iv")
        assert rows == [{"iv": "2 years 1 month 2 days"}]

        su.apply_deterministic_seed(con, 77)
        first = random.randint(0, 1_000_000)
        su.apply_deterministic_seed(con, 77)
        assert random.randint(0, 1_000_000) == first
    finally:
        con.close()

    assert su.validate_arrays_to_explode(("a", '"b(1)"', "my-col")) == ["a", '"b(1)"', '"my-col"']


def test_sqlutil_mutant_kills_lexer_and_mappings() -> None:
    """Kill lexer, unquoting, and column mapping boundary mutants."""
    assert su.explain_prefix("EXPLAIN  ANALYZE SELECT 1") == 17
    assert su.unquote_identifier("[a[[b]") == "a[b"
    assert su.unquote_identifier("[ab]") == "ab"
    assert su.unquote_identifier('""') == ""

    assert su.validate_read_only_sql("SELECT '''a' FROM t") is not None
    assert su.validate_read_only_sql("SELECT '''' FROM t") is not None
    su.validate_where_clause(r"E'a\'' = 'a'''")
    su.validate_where_clause("a = '1' -- inline comment\nAND b = 2")
    with pytest.raises(su.ReadOnlySQLViolationError):
        su.validate_where_clause(r"1=0 OR a = _e'\'; DROP TABLE t'")
    with pytest.raises(su.ReadOnlySQLViolationError):
        su.validate_read_only_sql(r"SELECT _e'\'; DROP TABLE t'")

    sources_mixed: list[object] = [{"name": "p", "mapping": {"a": "b"}}, "not_a_dict"]
    assert su.resolve_source_column_mapping(sources_mixed, "p", ["a"]) == {"a": "b"}

    sources_order = [
        {
            "name": "z_primary",
            "mapping": {"shared_raw": "shared_canon", "": "skip1", "skip2": "", "eq": "".join(["e", "q"])},
        },
        {"name": "a_secondary", "mapping": {"raw_s": "canon_s", "": "x", "y": ""}},
    ]
    assert su.resolve_source_column_mapping(sources_order, "a_secondary", ["shared_raw", "raw_s"]) == {
        "raw_s": "canon_s"
    }


def test_sqlutil_mutant_kills_tables_intervals_and_rules() -> None:
    """Kill table resolution, describe_cols, pair_id, interval, provenance, and split_top_level_or_rules mutants."""
    assert su.resolve_pair_id_col(["pk_r", "id_r"], "r", default="d") == "id_r"
    assert su.resolve_pair_id_col(["pk_r"], "r", default="d") == "d"

    con = duckdb.connect(":memory:")
    try:
        assert su.resolve_input_tables(con) == {}
        con.execute('CREATE TABLE "my weird tbl" (a INT)')
        assert su.describe_cols(con, "my weird tbl") == ["a"]

        con.execute(
            "CREATE TABLE a (id INT); CREATE TABLE src_a (id INT); CREATE TABLE norm_a (id INT); CREATE TABLE zzz (id INT)"
        )
        assert su.resolve_input_tables(con, {"link_mode": "link_only"}) == {
            "a": "src_a",
            "my weird tbl": "my weird tbl",
            "zzz": "zzz",
        }
        assert su.resolve_input_tables(con, {"sources": ["not_a_dict", {"name": "a"}]}) == {"a": "norm_a"}

        con.execute("CREATE TABLE src_uid_t (id INT, cust_id INT)")
        bad_uid_cfg = {"unique_id_column_name": "id", "sources": [{"name": "uid_t", "unique_id_col": 123}]}
        assert su.resolve_unique_id_col(con, "src_uid_t", bad_uid_cfg) == "id"

        _, iv_rows = su.fetch_arrow_page(con, "SELECT -(INTERVAL 1 MONTH) AS neg_mo, INTERVAL 4 MINUTE AS mins")
        assert iv_rows == [{"neg_mo": "-1 month", "mins": "00:04:00"}]
    finally:
        con.close()

    p_a = su.build_uk_rap_provenance({"seed": 42, "project": "one"})
    p_b = su.build_uk_rap_provenance({"seed": 42, "project": "two"})
    assert p_a["settings_hash16"] != p_b["settings_hash16"]
    assert su.split_top_level_or_rules("  l.a=r.a  ") == ["l.a=r.a"]
    assert su.split_top_level_or_rules(";") == [";"]


def test_sqlutil_kills_lexer_unquote_and_ast_guards() -> None:
    """Kill lexer, explain_prefix, unquoting, and AST replacement-scan mutants."""
    long_pfx = f"/* {'a' * 300} */ "
    assert su.explain_prefix(f"{long_pfx}EXPLAIN_FOO") is None
    assert su.explain_prefix(f"{long_pfx}EXPLAIN SELECT 1") == len(long_pfx) + 8
    assert su.explain_prefix("ANALYZE SELECT 1") is None
    assert su.explain_prefix("EXPLAIN A SELECT 1") == 8
    assert su.explain_prefix("EXPLAIN " + "ana" + "lyze SELECT 1") == 16

    assert su.unquote_identifier('"a`') == '"a`'
    assert su.unquote_identifier('"`') == '"`'
    assert su.unquote_identifier("[a") == "[a"
    assert su.unquote_identifier("a]") == "a]"

    for ok_sql in (
        "SELECT e",
        "SELECT 1 -- cr\r",
        "SELECT /* outer /* inner */ */ 1",
        "SELECT $tag$a$tag$ FROM t",
        'SELECT "table" FROM "table"',
    ):
        assert su.validate_read_only_sql(ok_sql) is not None

    su.validate_where_clause(r"E'a\'' = col1")
    su.validate_where_clause(r"a=e'x\''")
    su.validate_where_clause(r"E'a\\' = col1")

    for bad_sql in (
        "SELECT 1; SELECT 2",
        'SELECT * FROM "dir/tbl"',
        r'SELECT * FROM "dir\tbl"',
        'SELECT * FROM "a..b".c',
        'SELECT * FROM "foo.parquet".bar',
        "SELECT * FROM foo.csv.gz",
    ):
        with pytest.raises(su.ReadOnlySQLViolationError):
            su.validate_read_only_sql(bad_sql)


def test_sqlutil_kills_mapping_link_and_table_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill link mode, column mapping, TF cache, count cache, and input discovery mutants."""
    assert su.resolve_link_type({"link_mode": "link_only"}, 2) == "link_only"
    assert su.resolve_link_type({"link_mode": "link_only"}, 0) == "dedupe_only"
    assert su.resolve_link_type({"link_mode": "invalid_early_a"}, 2) == "invalid_early_a"

    sources = [
        {"name": "p", "mapping": {None: "x", "a": None, "".join(["eq"]): "eq", "b": "c"}},
        {"name": "a_other", "mapping": {"x": "y"}},
        {"name": "mid_target", "mapping": {None: "x", "d": None, "e": "f", "g": "c"}},
        {"name": "z_other", "mapping": {"p": "q"}},
    ]
    assert su.resolve_source_column_mapping(sources, "p", ["a", "eq", "b"]) == {"b": "c"}
    assert su.resolve_source_column_mapping(sources, "mid_target", ["d", "e"]) == {"e": "f"}

    sources_bad_m0: list[dict[str, Any]] = [
        {"name": "p", "mapping": "not_a_dict"},
        {"name": "s", "mapping": {"e": "f"}},
    ]
    assert su.resolve_source_column_mapping(sources_bad_m0, "s", ["e"]) == {"e": "f"}

    assert su.format_mapped_select_cols(["a", "b"], {None: "x", "a": ""}) == ['"a"', '"b"']
    assert su.format_mapped_select_cols(["a", "b"], {"a": "a", "missing": "b"}) == ['"a"', '"b"']
    assert su.format_mapped_select_cols(["col_x"], {"col_x": "".join(["col_", "x"])}) == ['"col_x"']

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE tf_one_col (tf_one_col VARCHAR); CREATE TABLE aa_tbl (id INT); CREATE TABLE norm_aa_tbl (id INT); CREATE TABLE src_cc (id INT); CREATE TABLE cc (id INT); CREATE TABLE __skip (id INT)"
        )
        su.invalidate_tf_cache(con, tmp_path / "missing_cache_dir")
        assert su.table_exists(con, "tf_one_col") is True

        assert su.resolve_input_tables(
            con, {"link_mode": "link_only", "sources": [{"name": ""}, {"name": "aa_tbl"}, {"name": "cc"}]}
        ) == {"aa_tbl": "norm_aa_tbl", "cc": "src_cc"}
        assert su.resolve_input_tables(con, {"link_mode": "link_only"}) == {"aa_tbl": "norm_aa_tbl", "cc": "src_cc"}
        assert su.resolve_active_clusters_table(con, "missing_clusters") is None

        con.execute("CREATE TABLE zero_tbl (id INT); CREATE TABLE src_case (cust_id INT)")
        zero_store = MagicMock()
        zero_store.get_table_count.return_value = 0
        assert su.count_table_rows(con, "zero_tbl", zero_store) == 0
        zero_store.update_table_count.assert_not_called()

        assert (
            su.resolve_unique_id_col(con, "src_case", {"sources": [{"name": "case", "unique_id_col": "CUST_ID"}]})
            == "cust_id"
        )
        monkeypatch.setattr(pq, "read_metadata", lambda _p: (_ for _ in ()).throw(RuntimeError("meta fail")))
        monkeypatch.setattr(su, "replace_atomic", lambda *_a: None)
        fake_con = SimpleNamespace(execute=lambda *_a: SimpleNamespace(fetchone=lambda: (None,)))
        assert su.copy_parquet_atomic(fake_con, "SELECT 1", tmp_path / "deep" / "dir" / "x.parquet") == 0
        assert (tmp_path / "deep" / "dir").is_dir()
    finally:
        con.close()


def test_sqlutil_kills_arrow_intervals_seed_and_explode() -> None:
    """Kill _fmt_interval int/2-tuple/3-tuple, non-Arrow fallback, apply_deterministic_seed, provenance sort_keys, and explode quote mutants."""
    iv_field = pa.field("iv", pa.month_day_nano_interval())

    class _FakeTable:
        schema = pa.schema([iv_field])

        def __init__(self, vals: list[Any]) -> None:
            self._vals = vals
            self.column_names = ["iv"]

        def column(self, _idx: int) -> Any:
            return SimpleNamespace(to_pylist=lambda: self._vals)

        def set_column(self, _idx: int, _name: str, arr: Any) -> Any:
            return _FakeTable(arr.to_pylist())

        def to_pylist(self) -> list[dict[str, Any]]:
            return [{"iv": v} for v in self._vals]

    fake_cur = SimpleNamespace(
        execute=lambda *_a: SimpleNamespace(
            to_arrow_table=lambda: _FakeTable([14, (3, 500), (0, 0, -500_000_000), (1, 0, 123_000_000), None])
        )
    )
    iv_cols, iv_rows = su.fetch_arrow_page(fake_cur, "SELECT iv")
    assert iv_cols == ["iv"]
    assert iv_rows == [
        {"iv": "1 year 2 months"},
        {"iv": "3 days 00:00:00.5"},
        {"iv": "-00:00:00.5"},
        {"iv": "1 month 00:00:00.123"},
        {"iv": None},
    ]

    short_cur = SimpleNamespace(
        description=[("id",), ("name",)], execute=lambda *_a: SimpleNamespace(fetchall=lambda: [(1,)])
    )
    assert su.fetch_arrow_page(short_cur, "SELECT id, name") == (["id", "name"], [{"id": 1}])

    spy_con = MagicMock()
    assert su.apply_deterministic_seed(spy_con) == 42
    spy_con.execute.assert_called_once_with("SELECT setseed(?)", [pytest.approx(42 / float(0x7FFFFFFF))])

    p1 = su.build_uk_rap_provenance({"a": 1, "b": 2})
    p2 = su.build_uk_rap_provenance({"b": 2, "a": 1})
    assert p1["settings_hash16"] == p2["settings_hash16"]
    assert su.split_top_level_or_rules("l.a = r.a OR l.b = r.b", dialect=None) == ["l.a = r.a", "l.b = r.b"]

    for bad_q in ('"(', '( "'):
        with pytest.raises(ValueError, match="Invalid SQL expression"):
            su.validate_arrays_to_explode([bad_q])


def test_sqlutil_kills_final_wave() -> None:
    """Kill remaining scanner, explain_prefix, unquote, cache, mapping, table-resolution, and interval mutants."""
    assert su.explain_prefix(f"/* {'a' * 300} */ EXPLAIN_FOO") is None
    assert su.explain_prefix("EXPLAIN A       SELECT 1") == 8
    assert su.explain_prefix("EXPLAIN SELECT  1") == 8
    assert su.unquote_identifier('"') == '"'
    assert su.unquote_identifier("`") == "`"
    assert su.unquote_identifier('`a"') == '`a"'
    assert su.unquote_identifier('[a"') == '[a"'

    for ok_sql in (
        "SELECT user_id, zip_code FROM t",
        "SELECT /**/ 1",
        "SELECT /*a*/ 1",
        "SELECT /*/*a*/ */ 1",
        "SELECT /*/**/*/ 1",
        "SELECT 'a'FROM t",
        "EXPLAIN SELECT  1",
    ):
        assert su.validate_read_only_sql(ok_sql) is not None
    su.validate_where_clause(r"E'' = col1")
    su.validate_where_clause("a='x'''")

    for bad_sql in ("SELECT 1 --\n; DROP TABLE t", "SELECT $tag$a$tag$; DROP TABLE t"):
        with pytest.raises(su.ReadOnlySQLViolationError):
            su.validate_read_only_sql(bad_sql)

    assert su.resolve_link_type({"link_mode": "link_only"}, 3) == "link_only"
    assert su.resolve_source_column_mapping(
        [{"name": "p", "mapping": {"".join(["eq"]): "eq", "b": "c"}}], "p", ["eq", "b"]
    ) == {"b": "c"}
    assert (
        su.resolve_source_column_mapping(
            [{"name": "p", "mapping": {}}, {"name": "s", "mapping": {"x": "".join(["x"])}}], "s", ["x"]
        )
        == {}
    )

    con = duckdb.connect(":memory:")
    try:
        su.invalidate_tf_cache(con, None)
        con.execute(
            "CREATE TABLE aa (id INT); CREATE TABLE norm_bb (id INT); CREATE TABLE src_bb (id INT); CREATE TABLE zz (id INT); CREATE TABLE src_zz (id INT); CREATE TABLE clusters_v2 (id INT)"
        )
        assert su.resolve_input_tables(
            con, {"link_mode": "link_only", "sources": [{"name": "aa"}, {"name": "bb"}, {"name": "zz"}]}
        ) == {"aa": "aa", "bb": "src_bb", "zz": "src_zz"}
        assert su.resolve_active_clusters_table(con, "a_missing") is None
        assert su.resolve_active_clusters_table(con, "z_missing") is None
        assert su.resolve_active_clusters_table(con, "".join(["clu", "sters"])) == "clusters_v2"
        _, iv_r = su.fetch_arrow_page(
            con, "SELECT INTERVAL '1 year 1 day' AS a, INTERVAL '2 days' AS b, INTERVAL '00:00:00.100000000' AS c"
        )
        assert iv_r == [{"a": "1 year 1 day", "b": "2 days", "c": "00:00:00.1"}]
    finally:
        con.close()


def test_sqlutil_kills_round4() -> None:
    """Kill remaining seed, interval, pair_id, unique_id, mapping, discovery, and where-comment mutants."""
    spy_con = MagicMock()
    su.apply_deterministic_seed(spy_con, 0x7FFFFFFF)
    assert spy_con.execute.call_args.args[1][0] == 1.0
    spy_con.reset_mock()
    su.apply_deterministic_seed(spy_con, 42)
    assert spy_con.execute.call_args.args[1][0] == 42 / float(0x7FFFFFFF)

    assert su.resolve_pair_id_col(["other_l", "other_r", "pk_l", "pk_r"], "l") == "pk_l"
    assert su.resolve_pair_id_col(["other_l", "other_r", "key_l", "key_r"], "r") == "key_r"
    assert su.resolve_pair_id_col(["other_l", "other_r", "pk_l"], "l") == "other_l"
    assert su.resolve_pair_id_col(["alpha_l", "alpha_r", "beta_l", "beta_r"], "r") == "alpha_r"

    assert su.resolve_source_column_mapping(
        [{"name": "p", "mapping": {None: "x", "a": None, "b": "c"}}], "p", ["None", "a", "b"]
    ) == {"b": "c"}
    assert su.resolve_source_column_mapping(
        [{"name": "p", "mapping": {}}, {"name": "s", "mapping": {None: "x", "d": None, "": "t", "u": "", "e": "f"}}],
        "s",
        ["None", "d", "", "u", "e"],
    ) == {"e": "f"}
    assert su.format_mapped_select_cols(["None", "a"], {None: "x", "a": ""}) == ['"None"', '"a"']

    for bad_w in ("a = $tag$x$tag$ -- eof", "a = 'x'-- eof", "a = ''''-- eof"):
        with pytest.raises(su.ReadOnlySQLViolationError):
            su.validate_where_clause(bad_w)
    with pytest.raises(su.ReadOnlySQLViolationError):
        su.validate_read_only_sql("SELECT * FROM foo.parquet")

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE src_raw2 (first_col INT, second_col INT)")
        assert su.resolve_unique_id_col(con, "src_raw2") == "first_col"
        su.drop_rel(con, "src_raw2")
        _, iv2 = su.fetch_arrow_page(con, "SELECT INTERVAL '11 months' AS m11, INTERVAL '12 months' AS m12")
        assert iv2 == [{"m11": "11 months", "m12": "1 year"}]
        con.execute("CREATE TABLE aa (id INT); CREATE TABLE norm_bb (id INT); CREATE TABLE src_bb (id INT)")
        assert su.resolve_input_tables(con, {"link_mode": "link_only"}) == {"aa": "aa", "bb": "src_bb"}
        con.execute("CREATE TABLE zz (id INT); CREATE TABLE src_zz (id INT)")
        assert su.resolve_input_tables(con, {"link_mode": "link_only"}) == {"aa": "aa", "bb": "src_bb", "zz": "src_zz"}
    finally:
        con.close()


def test_sqlutil_kills_round5_sql_and_explode(tmp_path: Any) -> None:
    """Kill remaining SQL-masking, unquote, mapping, provenance, OR-split, and explode-quote mutants."""
    from pathlib import Path
    from types import SimpleNamespace

    parsed_date = su.validate_read_only_sql(r"SELECT date'2024-01-01\'")
    assert parsed_date is not None
    assert su.unquote_identifier('"a""b"') == 'a"b'
    assert su.unquote_identifier("A]") == "A]"

    existing_dst = Path(tmp_path) / "existing_dir" / "dst.txt"
    existing_dst.parent.mkdir(parents=True, exist_ok=True)
    src_file = Path(tmp_path) / "src.txt"
    src_file.write_text("ok", encoding="utf-8")
    su.replace_atomic(src_file, existing_dst)
    assert existing_dst.read_text(encoding="utf-8") == "ok"

    none_cur = SimpleNamespace(execute=lambda *_a: SimpleNamespace(fetchone=lambda: None))
    null_cur = SimpleNamespace(execute=lambda *_a: SimpleNamespace(fetchone=lambda: (None,)))
    assert su.count_table_rows(none_cur, "t") == 0
    assert su.count_table_rows(null_cur, "t") == 0

    def _copy_none_execute(sql: str, *_a: Any) -> Any:
        if sql.startswith("COPY "):
            tmp_path_str = sql.split(" TO '", 1)[1].split("'", 1)[0]
            Path(tmp_path_str).write_bytes(b"not-parquet")
        return SimpleNamespace(fetchone=lambda: None)

    pq_none_cur = SimpleNamespace(execute=_copy_none_execute)
    assert su.copy_parquet_atomic(pq_none_cur, "SELECT 1", Path(tmp_path) / "empty.parquet") == 0

    assert su.resolve_source_column_mapping(
        [{"name": "p", "mapping": None}, {"name": "s", "mapping": {"a": "b"}}], "s", ["a"]
    ) == {"a": "b"}
    assert su.format_mapped_select_cols(["a", "b"], {"b": "a"}) == ['"b" AS "a"']
    assert su.format_mapped_select_cols(["b", "a"], {"a": "b"}) == ['"a" AS "b"']
    assert su.resolve_pair_id_col(cols=["col_a", "col_l"], side="a") == "col_a"
    assert su.build_uk_rap_provenance(cfg={"x": 1})["seed"] == 42

    assert su.split_top_level_or_rules("l.a::VARCHAR = r.a::VARCHAR OR l.b = r.b", dialect=None) == [
        "CAST(l.a AS TEXT) = CAST(r.a AS TEXT)",
        "l.b = r.b",
    ]
    assert su.split_top_level_or_rules("l.a::BYTEA = r.a::BYTEA OR l.b = r.b", dialect="postgres") == [
        "CAST(l.a AS BYTEA) = CAST(r.a AS BYTEA)",
        "l.b = r.b",
    ]
    assert su.split_top_level_or_rules("()") == ["()"]
    for bad_col in ('!a=b"', '"a=b!'):
        with pytest.raises(ValueError, match="Invalid SQL expression"):
            su.validate_arrays_to_explode([bad_col])


def test_sqlutil_kills_round5_discovery_and_pages() -> None:
    """Kill remaining DuckDB table discovery, unique_id, clusters, and Arrow/DBAPI page mutants."""
    from types import SimpleNamespace

    import pyarrow as pa

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE norm_a (id INT, cust_id INT); CREATE TABLE norm_b (id INT, cust_id INT)")
        assert su.describe_cols(con=con, table="norm_a") == ["id", "cust_id"]
        assert su.project_select_sql(con=con, table="norm_a") == 'SELECT "id", "cust_id" FROM "norm_a"'
        assert su.resolve_input_tables(con, {"link_mode": "link_only", "sources": [{"name": "a"}]}) == {"a": "norm_a"}
        assert su.resolve_input_tables(con, {"link_mode": "dedupe_only"}) == {"a": "norm_a"}
        dedupe_inc = su.resolve_input_tables(
            con, {"link_mode": "dedupe_only", "sources": [{"name": "a"}, {"name": "b", "incremental_delta": True}]}
        )
        assert dedupe_inc == {"a": "_fuse_dedupe_all"}
        assert (
            su.resolve_unique_id_col(con, "norm_a", {"sources": [{"name": "other", "unique_id_col": "cust_id"}]})
            == "cust_id"
        )
        uid_cfg = {"sources": [{"name": "other", "unique_id_col": 123}, {"name": "a", "unique_id_col": "cust_id"}]}
        assert su.resolve_unique_id_col(con, "norm_a", uid_cfg, source_name="a") == "cust_id"

        con.execute(
            "CREATE TABLE oo (id INT); CREATE TABLE src_oo (id INT); CREATE TABLE aa (id INT); CREATE TABLE src_aa (id INT)"
        )
        assert su.resolve_input_tables(con, {"link_mode": "link_only"}) == {
            "a": "norm_a",
            "b": "norm_b",
            "aa": "src_aa",
            "oo": "src_oo",
        }

        con.execute("CREATE TABLE clusters_v2 (unique_id INT, cluster_id INT)")
        assert su.resolve_active_clusters_table(con) == "clusters_v2"
        assert su.resolve_active_clusters_table(con, "missing_t") is None
        con.execute("CREATE TABLE clusters (unique_id INT, cluster_id INT)")
        assert su.resolve_active_clusters_table(con) == "clusters"

        _, z_rows = su.fetch_arrow_page(con, "SELECT INTERVAL '0 seconds' AS z")
        assert z_rows == [{"z": "00:00:00"}]
    finally:
        con.close()

    neg_tbl = pa.table({"d": pa.array([100], type=pa.decimal128(10, -2))})
    arrow_cur = SimpleNamespace(execute=lambda *_a: SimpleNamespace(to_arrow_table=lambda: neg_tbl))
    _, arrow_rows = su.fetch_arrow_page(arrow_cur, "SELECT d FROM t")
    assert type(arrow_rows[0]["d"]) is float

    dbapi_res = SimpleNamespace(fetchall=lambda: [(7,)])
    dbapi_cur = SimpleNamespace(
        description=[("id", "INT", None, None, None, None, None)], execute=lambda *_a: dbapi_res
    )
    cols, rows = su.fetch_arrow_page(dbapi_cur, "SELECT id FROM t")
    assert cols == ["id"]
    assert rows == [{"id": 7}]


def test_f017_normalize_lr_suffix_ast_guards_empty_whitespace_and_known_cols() -> None:
    """Verify F-017: sqlutil.normalize_lr_suffix_ast preserves _l/_r, whitespace bases, and known *_l/*_r literal columns."""
    ast_short = su.normalize_lr_suffix_ast("_l = _r")
    assert ast_short is not None
    assert ast_short.sql(dialect="duckdb") == "_l = _r"

    ast_ws = su.normalize_lr_suffix_ast('" _l" = " _r"')
    assert ast_ws is not None
    assert 'l." "' not in ast_ws.sql(dialect="duckdb")

    ast_known = su.normalize_lr_suffix_ast("first_name_l = first_name_r AND tag_l = 'X'", {"tag_l"})
    assert ast_known is not None
    sql_out = ast_known.sql(dialect="duckdb")
    assert "l.first_name = r.first_name" in sql_out
    assert "tag_l = 'X'" in sql_out
    assert "l.tag" not in sql_out


def test_f055_readonly_sql_blocks_duckdb_pragma_and_session_metadata_functions() -> None:
    """Verify F-055: validate_read_only_sql blocks all duckdb_*, pragma_*, current_query, and session introspection functions."""
    for ok_sql in (
        "SELECT current_date, current_timestamp",
        "SELECT duckdb_score, pragma_flag FROM t",
        'SELECT t.current_schema, "current_schema" FROM t',
    ):
        assert su.validate_read_only_sql(ok_sql) is not None

    blocked_queries = (
        "SELECT * FROM duckdb_databases()",
        'SELECT * FROM "duckdb_databases"()',
        "SELECT * FROM main.duckdb_tables()",
        "SELECT * FROM duckdb_variables()",
        "SELECT * FROM duckdb_memory()",
        "SELECT * FROM duckdb_columns()",
        "SELECT * FROM duckdb_functions()",
        "SELECT * FROM pragma_database_size()",
        "SELECT pragma_user_agent()",
        'SELECT "pragma_user_agent"()',
        "SELECT * FROM pragma_table_info('t')",
        "SELECT current_query()",
        "SELECT current_query_id()",
        "SELECT current_connection_id()",
        "SELECT current_transaction_id()",
        "SELECT current_database()",
        "SELECT current_schema()",
        "SELECT current_schema",
        "SELECT current_catalog()",
        "SELECT current_catalog",
        "SELECT current_schemas(true)",
        "SELECT getvariable('x')",
    )
    for bad_sql in blocked_queries:
        with pytest.raises(su.ReadOnlySQLViolationError):
            su.validate_read_only_sql(bad_sql)


def test_f106_resolve_local_abs_path_rejects_mixed_slash_unc_and_device_before_realpath(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify F-106: resolve_local_abs_path rejects UNC, mixed-slash UNC, Win32 device, and NT native paths before os.path.realpath."""
    import os

    def _boom_realpath(_p: Any) -> str:
        raise AssertionError("os.path.realpath must not be called for UNC or device prefixes")

    monkeypatch.setattr(os.path, "realpath", _boom_realpath)
    bad_paths = (
        r"\\evil\share\out.csv",
        "//evil/share/out.csv",
        r"\/evil\share\out.csv",
        r"/\evil/share/out.csv",
        r"\\?\UNC\evil\share\out.csv",
        r"\/?\UNC\evil\share\out.csv",
        r"/\?\C:\out.csv",
        r"\\.\pipe\out.csv",
        "//./COM1",
        r"\??\UNC\evil\share\out.csv",
        r"\??\C:\out.csv",
        "/??/C:/out.csv",
    )
    for bad in bad_paths:
        assert su.is_unc_or_device_path(bad) is True
        with pytest.raises(ValueError, match="local drive"):
            su.resolve_local_abs_path(bad, subject="Export destination")

    # Post-realpath symlink-to-UNC guard
    monkeypatch.setattr(os.path, "realpath", lambda _p: r"\\evil\share\resolved.csv")
    monkeypatch.setattr(os.path, "normpath", lambda p: str(p))
    with pytest.raises(ValueError, match="local drive"):
        su.resolve_local_abs_path("local_link.csv", subject="Export destination")


def test_f027_numeric_coercion_sigmoid_and_iter_rows() -> None:
    """Verify Layer-6 finite_float, non_bool_int, clamp_prob, sigmoid, and iter_rows helpers."""
    assert su.finite_float(3) == 3.0
    assert su.finite_float(-2.5) == -2.5
    for bad in (True, False, "1.0", float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            su.finite_float(bad, "x")

    assert su.non_bool_int(7) == 7
    for bad_int in (True, False, 1.5, "3"):
        with pytest.raises(ValueError, match="integer"):
            su.non_bool_int(bad_int, "n")

    assert su.clamp_prob(0.0) == pytest.approx(1e-6)
    assert su.clamp_prob(1.0) == pytest.approx(1.0 - 1e-6)
    assert su.clamp_prob(0.4, eps=0.05) == pytest.approx(0.4)
    for bad_eps in (0.0, 0.5, -0.1, 1.0):
        with pytest.raises(ValueError, match="eps"):
            su.clamp_prob(0.5, eps=bad_eps)

    assert su.sigmoid(0.0) == pytest.approx(0.5)
    assert su.sigmoid(1000.0, clamp=60.0) == pytest.approx(1.0)
    assert 0.0 < su.sigmoid(-1000.0, clamp=60.0) < 1e-20
    assert su.sigmoid(1000.0) == pytest.approx(1.0)
    assert su.sigmoid(-1000.0) >= 0.0

    con = duckdb.connect(":memory:")
    try:
        rows = list(su.iter_rows(con, "SELECT range AS i FROM range(?)", chunk_size=2, params=[5]))
        assert rows == [(0,), (1,), (2,), (3,), (4,)]
        rows_no_params = list(su.iter_rows(con, "SELECT 42", chunk_size=1))
        assert rows_no_params == [(42,)]
    finally:
        con.close()


def test_f026_f027_match_probability_source_view_and_path_confinement(tmp_path: Path) -> None:
    """Verify match_probability_sql, match_weight_to_probability, build_source_view_select_sql, and path confinement."""
    assert su.match_weight_to_probability(0.0) == pytest.approx(0.5)
    assert su.match_weight_to_probability(1000.0) == pytest.approx(1.0)
    assert su.match_weight_to_probability(float("nan")) == 0.0

    mp_sql = su.match_probability_sql('"scored_pairs"', ["unique_id_l", "Match_Probability"])
    assert mp_sql == 'SELECT CAST("Match_Probability" AS DOUBLE) AS match_probability FROM "scored_pairs"'
    mw_sql = su.match_probability_sql('"scored_pairs"', {"match_weight": "match_weight"})
    assert (
        mw_sql
        == 'SELECT 1.0 / (1.0 + pow(2.0, -CAST("match_weight" AS DOUBLE))) AS match_probability FROM "scored_pairs"'
    )
    assert su.match_probability_sql('"scored_pairs"', ["unique_id_l"]) is None

    pq_path = tmp_path / "src.parquet"
    assert "file_row_number=true" in su.build_source_view_select_sql(pq_path, ["id", "name"], {"name": "full_name"})
    assert 'SELECT "__row", "id" FROM' in su.build_source_view_select_sql(pq_path, ["__row", "id"])
    assert 'SELECT "__row" FROM' in su.build_source_view_select_sql(pq_path, ["__row"])
    assert "row_number() OVER (ORDER BY" in su.build_source_view_select_sql(pq_path, ["file_row_number", "id"])
    assert "row_number() OVER () AS __row, *" in su.build_source_view_select_sql(pq_path, [])

    assert su.is_reserved_windows_device_name("CON") is True
    assert su.is_reserved_windows_device_name("nul.txt") is True
    assert su.is_reserved_windows_device_name("regular.parquet") is False
    assert su.has_relative_drive("C:rel/out.parquet") is True
    assert su.has_relative_drive("sub/out.parquet") is False

    root = tmp_path / "root"
    root.mkdir()
    inside = su.confine_path_to_root("sub/a.parquet", root, subject="Parquet output", root_label="project dir")
    assert inside == (root / "sub" / "a.parquet").resolve()
    assert su.confine_path_to_root(root, root, strict_inside=False) == root.resolve()
    assert su.is_within_dir(root, root, strict_inside=False) is True
    assert su.is_within_dir(root, root, strict_inside=True) is False
    with pytest.raises(ValueError, match="drive-relative"):
        su.confine_path_to_root("C:rel.parquet", root, subject="Parquet output")
    with pytest.raises(ValueError, match="project dir"):
        su.confine_path_to_root("../escape.parquet", root, subject="Parquet output", root_label="project dir")


def test_normalize_project_rel_posix_boundaries(tmp_path: Path) -> None:
    """Cover virtual/empty/bare/relative/absolute/moved-project branches in normalize_project_rel_posix."""
    proj = tmp_path / "moved_proj"
    src_pq = proj / "sources" / "a.parquet"
    src_pq.parent.mkdir(parents=True)
    src_pq.write_bytes(b"PAR1")

    assert su.normalize_project_rel_posix("", proj) == ""
    assert su.normalize_project_rel_posix("   ", proj) == "   "
    mem_dyn = "".join([":mem", "ory:"])
    assert su.normalize_project_rel_posix(mem_dyn, proj) == mem_dyn
    assert su.normalize_project_rel_posix("plain_table_name", proj) == "plain_table_name"
    assert su.normalize_project_rel_posix("  bare.parquet  ", proj) == "bare.parquet"
    assert su.normalize_project_rel_posix("  sources/noext  ", proj) == "sources/noext"
    assert su.normalize_project_rel_posix(r"  sources\noext  ", proj) == "sources/noext"
    assert su.normalize_project_rel_posix("./sources/a.parquet", proj) == "sources/a.parquet"
    assert su.normalize_project_rel_posix(r"sources\a.parquet", proj) == "sources/a.parquet"
    assert su.normalize_project_rel_posix(str(src_pq), proj) == "sources/a.parquet"
    # Nested duplicate /sources/ segment exercises rsplit(marker, 1)[1]
    assert su.normalize_project_rel_posix("Z:/old_host/sources/sub/sources/a.parquet", proj) == "sources/a.parquet"
    assert su.normalize_project_rel_posix("C:/external/other.parquet", None) == "C:/external/other.parquet"
    assert su.normalize_project_rel_posix("C:/external/other.parquet", proj) == "C:/external/other.parquet"


def test_resolve_local_abs_path_expand_user_and_confine_case_and_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify expand_user tilde/UNC handling and confine_path_to_root case-folding and drive/POSIX roots."""
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("USERPROFILE", str(home_dir))
    monkeypatch.setenv("HOME", str(home_dir))

    expanded = su.resolve_local_abs_path("~/sub/data.csv", expand_user=True)
    assert expanded == (home_dir / "sub" / "data.csv").resolve()

    # Roaming UNC home rejects expanded UNC path before os.path.realpath runs
    with monkeypatch.context() as mp:
        mp.setattr(os.path, "expanduser", lambda _p: r"\\evil\roaming\data.csv")
        mp.setattr(os.path, "realpath", lambda _p: (_ for _ in ()).throw(AssertionError("realpath called on UNC")))
        with pytest.raises(ValueError, match="local drive root"):
            su.resolve_local_abs_path("~/data.csv", expand_user=True)

    # Case-mismatched Windows prefix normalization under confine_path_to_root
    with monkeypatch.context() as mp:
        mp.setattr(os, "sep", "\\")
        mp.setattr(
            os.path, "realpath", lambda p: r"C:\RootDir" if str(p) == "ROOT_SENTINEL" else r"c:\rootdir\sub\out.parquet"
        )
        mp.setattr(os.path, "normpath", lambda p: str(p))
        mp.setattr(os.path, "normcase", lambda p: str(p).lower())
        confined = su.confine_path_to_root(r"c:\rootdir\sub\out.parquet", "ROOT_SENTINEL")
        assert str(confined) == r"C:\RootDir\sub\out.parquet"

    # Drive root (Windows) and POSIX root prefix formatting
    with monkeypatch.context() as mp:
        mp.setattr(os.path, "realpath", lambda p: str(p))
        mp.setattr(os.path, "normpath", lambda p: str(p))
        if os.name == "nt":
            assert str(su.confine_path_to_root(r"C:\sub\out.parquet", "C:\\")) == r"C:\sub\out.parquet"
        else:
            assert str(su.confine_path_to_root("/sub/out.parquet", "/")) == "/sub/out.parquet"


def test_pr43_64_safe_identifier_and_ingest_schema_length_cap() -> None:
    """Verify PR43-64 aligns SAFE_IDENTIFIER_REGEX (<=128 chars) with compiler.py and ingest_projects schemas."""
    from pydantic import ValidationError

    from fused_engine.schemas.ingest_projects import (
        ProjectConfigDetailResponse,
        SourceConfigEntry,
        SourceIngestRequest,
        SourceUniqueIdRequest,
        SourceUniqueIdUpdateResponse,
    )

    ok_128 = "a" * 128
    bad_129 = "a" * 129
    assert su.SAFE_IDENTIFIER_REGEX.fullmatch(ok_128) is not None
    assert su.SAFE_IDENTIFIER_REGEX.fullmatch(bad_129) is None
    assert SourceIngestRequest(name="src", file_path="data/a.csv", unique_id_col=ok_128).unique_id_col == ok_128
    assert SourceUniqueIdRequest(source_name="src", unique_id_col=ok_128).unique_id_col == ok_128
    assert SourceConfigEntry(name="src", unique_id_col=ok_128).unique_id_col == ok_128
    assert SourceUniqueIdUpdateResponse(source_name="src", unique_id_col=ok_128).unique_id_col == ok_128
    assert ProjectConfigDetailResponse(name="p", unique_id_column_name=ok_128).unique_id_column_name == ok_128

    for bad_id in (bad_129, "bad-id", "123id", "record id", ""):
        with pytest.raises(ValidationError):
            SourceIngestRequest(name="src", file_path="data/a.csv", unique_id_col=bad_id)
        with pytest.raises(ValidationError):
            SourceUniqueIdRequest(source_name="src", unique_id_col=bad_id)
        with pytest.raises(ValidationError):
            SourceConfigEntry(name="src", unique_id_col=bad_id)
        with pytest.raises(ValidationError):
            SourceUniqueIdUpdateResponse(source_name="src", unique_id_col=bad_id)
        with pytest.raises(ValidationError):
            ProjectConfigDetailResponse(name="p", unique_id_column_name=bad_id)


def test_coercion_mutation_edge_cases() -> None:
    import hashlib
    import math
    from unittest.mock import MagicMock, patch

    import pyarrow as pa

    from fused_engine.sqlutil.coercion import derive_table_sample_seed, fetch_arrow_page, iter_rows, sigmoid

    # sigmoid negative branch + exact clamping at +/-500
    assert math.isclose(sigmoid(-2.0), math.exp(-2.0) / (1.0 + math.exp(-2.0)), rel_tol=1e-12)
    assert math.isclose(sigmoid(0.0), 0.5, rel_tol=1e-12)
    assert math.isclose(sigmoid(-1000.0, clamp=10.0), math.exp(-10.0) / (1.0 + math.exp(-10.0)), rel_tol=1e-12)
    assert math.isclose(sigmoid(1000.0, clamp=10.0), 1.0 / (1.0 + math.exp(-10.0)), rel_tol=1e-12)
    assert math.isclose(sigmoid(500.0), 1.0 / (1.0 + math.exp(-500.0)), rel_tol=1e-12)

    # iter_rows default chunk_size=10_000
    cur = MagicMock()
    cur.fetchmany.side_effect = [[(1,)], []]
    con = MagicMock()
    con.execute.return_value = cur
    assert list(iter_rows(con, "SELECT 1")) == [(1,)]
    cur.fetchmany.assert_called_with(10_000)

    # interval formatting via public fetch_arrow_page: 2-tuple, negative months/ns, singular vs plural
    iv_col = MagicMock()
    iv_col.to_pylist.return_value = [(1, 500), (-13, -1, -1_000_000_000), (-26, -2, 0), (0, 0, 0)]
    iv_tbl = MagicMock()
    iv_tbl.schema = pa.schema([pa.field("iv", pa.month_day_nano_interval())])
    iv_tbl.column.return_value = iv_col
    iv_tbl.set_column.side_effect = lambda _i, name, col: pa.table({name: col})
    iv_cur = MagicMock()
    iv_cur.execute.return_value.to_arrow_table.return_value = iv_tbl
    _, iv_rows = fetch_arrow_page(iv_cur, "SELECT iv")
    assert [r["iv"] for r in iv_rows] == [
        "1 day 00:00:00.5",
        "-1 year -1 month -1 day -00:00:01",
        "-2 years -2 months -2 days",
        "00:00:00",
    ]

    # derive_table_sample_seed: index <= 0 returns base, index > 0 matches exact blake2b little-endian 31-bit
    assert derive_table_sample_seed(42, 0) == 42
    assert derive_table_sample_seed(42, -3) == 42
    expected_1 = int.from_bytes(hashlib.blake2b(b"42:1", digest_size=4).digest(), "little") & 0x7FFFFFFF
    assert derive_table_sample_seed(42, 1) == expected_1
    assert 0 <= expected_1 <= 0x7FFFFFFF

    # Collision branch: when derived == base, increments by 1 masked to 31-bit
    fake_digest = MagicMock()
    fake_digest.digest.return_value = (0x7FFFFFFF).to_bytes(4, "little")
    with patch("fused_engine.sqlutil.coercion.hashlib.blake2b", return_value=fake_digest):
        assert derive_table_sample_seed(0x7FFFFFFF, 1) == 0
    fake_digest2 = MagicMock()
    fake_digest2.digest.return_value = (123).to_bytes(4, "little")
    with patch("fused_engine.sqlutil.coercion.hashlib.blake2b", return_value=fake_digest2):
        assert derive_table_sample_seed(123, 1) == 124


def test_identifiers_mutation_edge_cases() -> None:
    from fused_engine.sqlutil.identifiers import (
        canon_src_sql,
        format_join_key_expr,
        preferred_uid_from_cfg,
        reconcile_link_type,
        unquote_identifier,
    )

    # unquote_identifier edge cases (L31)
    assert unquote_identifier("a") == "a"
    assert unquote_identifier('""') == ""
    assert unquote_identifier("[col]") == "col"
    assert unquote_identifier('"a""b"') == 'a"b'

    # canon_src_sql fast-path vs non-fast-path (L72)
    assert canon_src_sql("'default'") == "'default'"
    assert canon_src_sql("'default'", lower=False) != "'default'"
    assert canon_src_sql("'default'", default_empty="other") != "'default'"
    assert canon_src_sql("'default'", source_canon_map={"default": "x"}) != "'default'"

    # reconcile_link_type (L128-L131)
    assert reconcile_link_type({"link_type": "dedupe_only"}, {"link_mode": "link_only"}, 2) == "link_only"
    assert reconcile_link_type({"link_type": "dedupe_only"}, {"link_mode": "link_only"}, 1) == "dedupe_only"
    assert reconcile_link_type("link_only", {"link_mode": "dedupe_only"}, 2) == "link_only"
    assert reconcile_link_type({"link_type": None}, {"link_mode": "link_and_dedupe"}, 2) == "link_and_dedupe"
    assert reconcile_link_type({}, {}, 2) == "dedupe_only"

    # preferred_uid_from_cfg (L281-L289)
    assert preferred_uid_from_cfg({"unique_id_column_name": "custom_id"}) == "custom_id"
    assert (
        preferred_uid_from_cfg({"unique_id_column_name": "unique_id", "sources": [{"unique_id_col": "rec_no"}]})
        == "rec_no"
    )
    assert (
        preferred_uid_from_cfg(
            {"unique_id_column_name": "unique_id", "sources": [{"unique_id_col": "a"}, {"unique_id_col": "b"}]}
        )
        == "unique_id"
    )
    assert preferred_uid_from_cfg({"sources": [{"unique_id_col": "  "}, {"unique_id_col": "only_one"}]}) == "only_one"
    assert preferred_uid_from_cfg({"sources": []}) is None

    # format_join_key_expr (L297-L307)
    assert (
        format_join_key_expr("uid", "src", "jk", "l", multi_source=True, quoted_alias=True)
        == 'concat(CAST("src" AS VARCHAR), \'-__-\', CAST("uid" AS VARCHAR)) AS "join_key_l"'
    )
    assert (
        format_join_key_expr("uid", "src", "jk", "r", multi_source=True, quoted_alias=False)
        == 'concat(CAST("src" AS VARCHAR), \'-__-\', CAST("uid" AS VARCHAR)) AS join_key_r'
    )
    assert format_join_key_expr("join_key_l", "src", "jk", "l", multi_source=True) == '"jk"'
    assert format_join_key_expr("uid", None, "jk", "l", multi_source=True) == '"jk"'
    assert format_join_key_expr("uid", None, None, "l", multi_source=True) == '"uid" AS "join_key_l"'
    assert format_join_key_expr("uid", None, "jk", "l", multi_source=False) == '"uid" AS "join_key_l"'
    assert format_join_key_expr("join_key_l", None, "jk", "l", multi_source=False) == '"jk"'
    assert format_join_key_expr(None, None, None, "l", multi_source=False) is None


def test_f026_source_canonicalization_parity_across_python_duckdb_and_sqlite(tmp_path: Path) -> None:
    """Verify F-026: canonical_source_name, canon_src_sql, and SQLite labels_current view agree on all prefix chains."""
    from sqlalchemy import text

    from fused_engine.storage.database import create_sqlite_engine, run_migrations
    from fused_engine.storage.models import Label, LabelSet
    from fused_engine.storage.store import ProjectStore

    samples = [
        ("people", "people"),
        ("src_people", "people"),
        ("norm_people", "people"),
        ("input_people", "people"),
        ("src_src_people", "people"),
        ("src_norm_orders", "orders"),
        ("norm_norm_orders", "orders"),
        ("input_src_norm_Orders", "orders"),
        ("NORM_SRC_input_People", "people"),
        ("src_", "default"),
        ("   ", "default"),
    ]
    with duckdb.connect(":memory:") as dcon, ProjectStore.open_project(tmp_path / "f026_parity") as store:
        with store.get_sqlite_session() as sess:
            sess.add(LabelSet(id="ls_f026", name="F026", kind="human"))
            sess.flush()
            for idx, (raw, _) in enumerate(samples):
                sess.add(
                    Label(
                        id=f"lbl_f026_{idx:02d}",
                        label_set_id="ls_f026",
                        uid_l=f"u{idx}",
                        src_l=raw,
                        uid_r=f"v{idx}",
                        src_r="zzz_peer",
                        clerical_match_score=1.0,
                        reviewer="u",
                        queue_source="manual",
                    )
                )
            sess.commit()
            lc_map: dict[str, str] = {
                str(u): str(s)
                for u, s in sess.execute(
                    text("SELECT uid_l, src_l FROM labels_current WHERE label_set_id = 'ls_f026'")
                ).fetchall()
            }
        for idx, (raw, expected) in enumerate(samples):
            py_val = su.canonical_source_name(raw, lower=True) or "default"
            duck_row = dcon.execute(f"SELECT {su.canon_src_sql(su.sql_str(raw))}").fetchone()
            assert py_val == expected
            assert duck_row == (expected,)
            assert lc_map[f"u{idx}"] == expected

        # Verify run_migrations refreshes a stale 1.3.0 labels_current view automatically
        db_path = store.sqlite_path
        with store.get_sqlite_session() as sess:
            sess.execute(text("DROP VIEW IF EXISTS labels_current"))
            sess.execute(text("CREATE VIEW labels_current AS SELECT * FROM labels"))
            sess.commit()
    eng = create_sqlite_engine(db_path)
    try:
        run_migrations(eng, db_path)
        with eng.connect() as conn:
            refreshed = conn.execute(
                text("SELECT src_l FROM labels_current WHERE label_set_id = 'ls_f026' AND uid_l = 'u7'")
            ).scalar()
        assert refreshed == "orders"
    finally:
        eng.dispose()


def test_expressions_explain_comments_and_quotes_mutant_kills() -> None:
    """Kill surviving mutants in explain_prefix, is_explain_analyze, comment scanners, and quote masking."""
    assert su.explain_prefix("EXPLAIN (FORMAT JSON) SELECT 1") == 22
    assert su.explain_prefix("EXPLAIN (FORMAT 'JSON', ANALYZE FALSE) SELECT 1") == 39
    assert su.explain_prefix("EXPLAIN (ANALYZE /* ) */) SELECT 1") == 26
    assert su.explain_prefix("EXPLAIN ('(ANALYZE)') SELECT 1") == 22
    assert su.explain_prefix("EXPLAIN(ANALYZE) SELECT 1") == 17
    assert su.explain_prefix("EXPLAIN (ANALYZE)") is None
    assert su.explain_prefix("EXPLAIN (ANALYZE") is None
    assert su.explain_prefix("EXPLAIN ANALYZE(SELECT 1)") is None
    assert su.explain_prefix("EXPLAIN /* c */ SELECT 1") == 16

    assert su.is_explain_analyze("EXPLAIN (ANALYZE) SELECT 1") is True
    assert su.is_explain_analyze("EXPLAIN (ANALYZE TRUE) SELECT 1") is True
    assert su.is_explain_analyze("EXPLAIN (ANALYZE FALSE) SELECT 1") is False
    assert su.is_explain_analyze("EXPLAIN (ANALYZE 0) SELECT 1") is False
    assert su.is_explain_analyze("EXPLAIN (FORMAT JSON) SELECT 1") is False
    assert su.is_explain_analyze("EXPLAIN (FORMAT 'ANALYZE') SELECT 1") is False

    assert su.validate_read_only_sql("SELECT 1 --") is not None
    assert su.validate_read_only_sql("SELECT 1 --\nFROM t") is not None
    assert su.validate_read_only_sql("SELECT date'2024-01-01' FROM t") is not None
    assert su.validate_read_only_sql("SELECT time'12:00:00' FROM t") is not None
    assert su.validate_read_only_sql("SELECT e FROM t") is not None
    assert su.validate_read_only_sql("SELECT 'a''' FROM t") is not None
    assert su.validate_read_only_sql('SELECT "a""" FROM t') is not None

    for bad_sql in (
        "SELECT 1 --\n; DROP TABLE t",
        "SELECT /*/",
        "SELECT /*/**/ 1",
        "SELECT 1 /* a /* b */",
        "EXPLAIN (ANALYZE",
        "EXPLAIN (ANALYZE)",
        r"SELECT E'\\' ; DROP TABLE t",
        "SELECT $tag$unclosed",
    ):
        with pytest.raises(su.ReadOnlySQLViolationError):
            su.validate_read_only_sql(bad_sql)

    for bad_wc in ("1=1 GROUP BY a", "1=1 HAVING 1=1", "1=1 UNION SELECT 1"):
        with pytest.raises(su.ReadOnlySQLViolationError):
            su.validate_where_clause(bad_wc)


def test_expressions_ast_lr_prob_and_view_select_mutant_kills(tmp_path: Path) -> None:
    """Kill surviving mutants in split_top_level_or_rules, explode, normalize_lr_suffix_ast, match_weight_to_probability, and build_source_view_select_sql."""
    import sqlglot

    assert su.split_top_level_or_rules("-- only comment") == ["-- only comment"]
    assert su.split_top_level_or_rules("l.a = r.a") == ["l.a = r.a"]

    assert su.validate_arrays_to_explode(['"', '"x"', '"a(b)"']) == ['""""', "x", '"a(b)"']
    with pytest.raises(ValueError, match="arrays_to_explode"):
        su.validate_arrays_to_explode(["x'y"])

    ast_pref = su.normalize_lr_suffix_ast("l.first_name_l = r.first_name_r AND first_name_l = first_name_r")
    assert ast_pref is not None
    assert ast_pref.sql(dialect="duckdb") == "l.first_name_l = r.first_name_r AND l.first_name = r.first_name"
    ast_expr = sqlglot.parse_one("email_l = email_r", read="duckdb")
    ast_obj = su.normalize_lr_suffix_ast(ast_expr)
    assert ast_obj is not None
    assert ast_obj.sql(dialect="duckdb") == "l.email = r.email"
    assert su.normalize_lr_suffix_ast("SELECT (((") is None

    assert su.match_weight_to_probability(-1000.0) == pytest.approx(2.0 ** (-500.0))
    assert su.match_weight_to_probability(100.0, clamp=10.0) == pytest.approx(1.0 / (1.0 + 2.0 ** (-10.0)))
    assert su.match_weight_to_probability(-100.0, clamp=10.0) == pytest.approx(1.0 / (1.0 + 2.0**10.0))
    assert su.match_weight_to_probability(float("inf")) == 0.0
    assert su.match_weight_to_probability(float("-inf")) == 0.0

    pq_path = tmp_path / "view_src.parquet"
    sql_row = su.build_source_view_select_sql(pq_path, ["__row", "AAA", "zzz"])
    assert sql_row.startswith('SELECT "__row", "AAA", "zzz" FROM read_parquet(')
    sql_frn = su.build_source_view_select_sql(pq_path, ["a_col", "id"])
    assert "file_row_number + 1 AS __row" in sql_frn
    assert "ORDER BY" not in sql_frn


def test_paths_unc_confinement_and_local_abs_mutant_kills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving mutants in sqlutil.paths UNC/device, drive, within_dir, confine, and resolve_local_abs_path."""
    assert su.is_unc_or_device_path("\\") is False
    assert su.is_unc_or_device_path("//") is True
    assert su.is_unc_or_device_path("/a") is False
    assert su.is_unc_or_device_path(r"\??") is False
    assert su.is_unc_or_device_path("\\??\\") is True
    assert su.is_unc_or_device_path(r"\??a") is False

    assert su.has_relative_drive("C:\\abs\\file.parquet") is False
    assert su.has_relative_drive("C:rel.parquet") is True
    assert su.has_relative_drive("C:") is True

    root = tmp_path / "root"
    root.mkdir()
    assert su.is_within_dir(root, root) is True
    assert su.is_within_dir(root.parent, root) is False
    assert su.is_within_dir(root / "sub", root, strict_inside=True) is True
    assert su.confine_path_to_root(root / "sub", root, strict_inside=False) == (root / "sub").resolve()
    with pytest.raises(ValueError, match="allowed directory"):
        su.confine_path_to_root(root, root)

    tilde_res = su.resolve_local_abs_path("~/rel.csv", expand_user=False)
    assert tilde_res == (Path.cwd() / "~" / "rel.csv").resolve()
    with monkeypatch.context() as mp:
        mp.setattr(os, "name", "posix")
        mp.setattr(os, "sep", "/")
        mp.setattr(os.path, "realpath", lambda p: str(p))
        mp.setattr(os.path, "normpath", lambda p: str(p))
        assert su.resolve_local_abs_path("/posix/path") == Path("/posix/path")
        with pytest.raises(ValueError, match="local filesystem root"):
            su.resolve_local_abs_path("relative/path")
    with monkeypatch.context() as mp:
        mp.setattr(os, "name", "nt")
        mp.setattr(os.path, "realpath", lambda _p: "bad_no_drive")
        mp.setattr(os.path, "normpath", lambda p: str(p))
        with pytest.raises(ValueError, match="local drive root"):
            su.resolve_local_abs_path("local.csv")


def test_paths_resources_atomic_and_rel_posix_mutant_kills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving mutants in sqlutil.paths resource discovery, retry, atomic Parquet I/O, and rel_posix."""
    shallow_pkg = tmp_path / "pkg_root" / "sqlutil.py"
    shallow_pkg.parent.mkdir(parents=True)
    monkeypatch.setattr(su, "__file__", str(shallow_pkg))
    monkeypatch.setattr(sys, "executable", "")
    assert su.resolve_resources_dir().name == "resources"

    retry_cfg: Any = su.replace_atomic.retry
    assert retry_cfg.stop.max_attempt_number == 5
    assert retry_cfg.reraise is True
    assert retry_cfg.wait.multiplier == pytest.approx(0.05)
    assert retry_cfg.wait.min == pytest.approx(0.05)
    assert retry_cfg.wait.max == pytest.approx(0.5)
    monkeypatch.setattr(su.replace_atomic.retry, "wait", tenacity.wait_none())
    monkeypatch.setattr(Path, "replace", lambda *_a: (_ for _ in ()).throw(PermissionError("always_locked")))
    p_src = tmp_path / "perm_src.txt"
    p_src.write_text("x", encoding="utf-8")
    with pytest.raises(PermissionError, match="always_locked"):
        su.replace_atomic(p_src, tmp_path / "perm_dst.txt")

    monkeypatch.undo()
    with duckdb.connect(":memory:") as con:
        empty_pq = tmp_path / "empty_rows.parquet"
        assert su.copy_parquet_atomic(con, "SELECT 1 AS id WHERE 1 = 0", empty_pq) == 0
        monkeypatch.setattr(pq, "read_metadata", lambda _p: (_ for _ in ()).throw(RuntimeError("no_meta")))
        assert su.copy_parquet_atomic(con, "SELECT 1 AS id WHERE 1 = 0", empty_pq) == 0

    proj = tmp_path / "proj_rel"
    custom_pq = proj / "custom_dir" / "data.parquet"
    custom_pq.parent.mkdir(parents=True)
    custom_pq.write_bytes(b"PAR1")
    assert su.normalize_project_rel_posix(str(custom_pq), proj) == "custom_dir/data.parquet"
    assert su.normalize_project_rel_posix("sub/noext", proj) == "sub/noext"


def test_sqlutil_expressions_long_sql_and_edge_mutant_kills() -> None:
    """Kill surviving expressions.py mutants in comment/quote/explain scanners, AST checks, and match_weight_to_probability."""
    pad = " " * 300
    assert su.validate_read_only_sql(f"SELECT 1 {pad} -- long eof comment") is not None
    assert su.validate_read_only_sql(f"SELECT /* {pad} */ 1") is not None
    assert su.validate_read_only_sql(f"SELECT '{pad}''' FROM t") is not None
    assert su.explain_prefix(f"EXPLAIN (FORMAT JSON) {pad} SELECT 1") == len(f"EXPLAIN (FORMAT JSON) {pad} ")
    assert su.explain_prefix(f"EXPLAIN {pad} SELECT 1") == len(f"EXPLAIN {pad} ")

    with pytest.raises(su.ReadOnlySQLViolationError):
        su.validate_read_only_sql("SELECT /*/* */ 1")
    with pytest.raises(su.ReadOnlySQLViolationError):
        su.validate_read_only_sql("SELECT 'a b' FROM t'extra")
    assert su.validate_read_only_sql("SELECT 'a b' FROM t") is not None
    assert su.validate_read_only_sql("SELECT '' FROM t") is not None
    assert su.validate_read_only_sql("SELECT 'a''b'") is not None
    assert su.validate_read_only_sql("SELECT ''") is not None

    assert su.explain_prefix("EXPLAIN (FORMAT $) SELECT 1") == 19
    assert su.explain_prefix("EXPLAIN ((ANALYZE)) SELECT 1") == 20
    assert su.explain_prefix("EXPLAIN $a") == 8
    assert su.explain_prefix(" EXPLAIN ANALYZE(SELECT 1)") is None
    assert su.is_explain_analyze("/* ANALYZE */ EXPLAIN (FORMAT JSON) SELECT 1") is False
    assert su.is_explain_analyze("EXPLAIN (FORMAT JSON) SELECT analyze") is False
    assert su.is_explain_analyze('EXPLAIN (FORMAT JSON)"analyze"') is False
    assert su.is_explain_analyze('EXPLAIN (FORMAT JSON1)"analyze"') is False
    assert su.is_explain_analyze(r"EXPLAIN (_e'\' ANALYZE) SELECT 1") is True
    assert su.is_explain_analyze(r"EXPLAIN ({e'\'') SELECT 1") is False

    assert su.PROHIBITED_FILE_FUNC_PATTERN.search("SELECT read_csv('a')") is not None
    assert su.PROHIBITED_FILE_FUNC_PATTERN.search("SELECT query_table('a')") is not None
    with pytest.raises(su.ReadOnlySQLViolationError):
        su.validate_read_only_sql("SELECT * FROM read_parquet")
    with pytest.raises(su.ReadOnlySQLViolationError):
        su.validate_read_only_sql("SELECT 1; /* c */")

    with pytest.raises(TypeError):
        su.match_weight_to_probability(1.0, 10.0)  # type: ignore[call-arg]
    assert su.match_weight_to_probability(-500.0) == pytest.approx(2.0 ** (-500.0), rel=1e-12)


def test_sqlutil_identifiers_and_coercion_mutant_kills() -> None:
    """Kill surviving identifiers.py and coercion.py mutants including injective SQL keys and sigmoid/seed bounds."""
    import hashlib
    import math
    from unittest.mock import patch

    from fused_engine.sqlutil.identifiers import injective_pair_key_sql, injective_uid_sql

    with pytest.raises(TypeError):
        su.canonical_source_name("src", True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        su.resolve_unique_id_col(None, "tbl", None, "src")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        su.format_join_key_expr("uid", "src", "jk", "l", True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        list(su.iter_rows(MagicMock(), "SELECT 1", 10))  # type: ignore[call-arg]

    con = duckdb.connect(":memory:")
    try:
        assert con.execute(
            f"SELECT {su.canon_src_sql(su.sql_str('SRC_SA'), {'sa': 'Sales_A'}, lower=False)}"
        ).fetchone() == ("Sales_A",)
        assert con.execute(
            f"SELECT {injective_uid_sql('uid', 'src')} FROM (VALUES (1, 'People'), (2, NULL)) AS t(uid, src)"
        ).fetchall() == [("S6:people:1",), ("N:2",)]
        assert con.execute(
            f"SELECT {injective_uid_sql('uid', 'src', lower_src=False)} FROM (VALUES (1, 'People'), (NULL, 'People')) AS t(uid, src)"
        ).fetchall() == [("S6:People:1",), (None,)]
        assert con.execute(
            f"SELECT {injective_pair_key_sql('b', 'a')} FROM (VALUES ('2', '10')) AS t(a, b)"
        ).fetchone() == ("2:10:2",)
    finally:
        con.close()

    assert su.resolve_link_type({"link_mode": "aaa"}, 2) == "aaa"
    assert su.reconcile_link_type({"link_type": "aaa"}, {"link_mode": "link_only"}, 2) == "aaa"
    assert su.reconcile_link_type({"link_type": "dedupe_only"}, {"link_mode": "link_only"}, 3) == "link_only"

    dyn_eq = "".join(["eq", "_col"])
    dyn_uid = "".join(["unique", "_id"])
    assert su.resolve_source_column_mapping(
        [{"name": "p", "mapping": {"eq_col": dyn_eq, "a": "b"}}], "p", ["eq_col", "a"]
    ) == {"a": "b"}
    assert (
        su.resolve_source_column_mapping(
            [{"name": "p", "mapping": {}}, {"name": "s", "mapping": {"x_col": "".join(["x", "_col"])}}], "s", ["x_col"]
        )
        == {}
    )
    assert (
        su.resolve_source_column_mapping(
            [{"name": "p", "mapping": {}}, {"name": "z_other", "mapping": {"x": "y"}}], "a_missing", ["x"]
        )
        == {}
    )
    assert su.format_mapped_select_cols(["eq_col", "b"], {"eq_col": dyn_eq}) == ['"eq_col"', '"b"']
    assert su.preferred_uid_from_cfg({"unique_id_column_name": dyn_uid, "sources": [{"unique_id_col": "rec"}]}) == "rec"

    assert su.sigmoid(-600.0) == pytest.approx(math.exp(-500.0), rel=1e-12)
    assert su.sigmoid(0.5, clamp=0.2) == pytest.approx(1.0 / (1.0 + math.exp(-0.2)), rel=1e-12)
    assert su.sigmoid(0.0, clamp=-1.0) == pytest.approx(1.0 / (1.0 + math.exp(1.0)), rel=1e-12)

    fake_digest = MagicMock()
    fake_digest.digest.return_value = (2).to_bytes(4, "little")
    with patch.object(hashlib, "blake2b", return_value=fake_digest):
        assert su.derive_table_sample_seed(2, 1) == 3


def test_sqlutil_paths_and_duckdb_ops_mutant_kills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving paths.py and duckdb_ops.py mutants."""
    assert su.is_unc_or_device_path("/00/foo") is False
    assert su.is_unc_or_device_path("/ZZ/foo") is False
    with pytest.raises(TypeError):
        su.is_within_dir(tmp_path, tmp_path, False)  # type: ignore[call-arg]
    assert su.is_within_dir(tmp_path / "zzz_out", tmp_path / "aaa_root", strict_inside=False) is False
    assert su.resolve_local_abs_path("~/rel_default.csv") == (Path.cwd() / "~" / "rel_default.csv").resolve()

    with monkeypatch.context() as mp:
        mp.setattr(os, "name", "".join(["n", "t"]))
        mp.setattr(os.path, "realpath", lambda _p: "bad_no_drive")
        mp.setattr(os.path, "normpath", lambda p: str(p))
        with pytest.raises(ValueError, match="local drive root"):
            su.resolve_local_abs_path("local.csv")

    anchor_root = Path(tmp_path.anchor).resolve()
    with monkeypatch.context() as mp:
        mp.delenv("FUSE_RESOURCES_DIR", raising=False)
        mp.setattr(su, "__file__", str(anchor_root / "a" / "sqlutil.py"))
        mp.setattr(sys, "executable", "")
        mp.setattr(Path, "is_dir", lambda _self: False)
        assert su.resolve_resources_dir() == anchor_root / "resources"

    src_at = tmp_path / "at_src.txt"
    src_at.write_text("hi", encoding="utf-8")
    deep_dst = tmp_path / "new_p1" / "new_p2" / "at_dst.txt"
    su.replace_atomic(src_at, deep_dst)
    assert deep_dst.read_text(encoding="utf-8") == "hi"


def test_sqlutil_duckdb_ops_mutant_kills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving duckdb_ops.py and copy_parquet_atomic mutants."""
    recorded_sqls: list[str] = []
    with duckdb.connect(":memory:") as con:
        orig_exec = con.execute

        class _SpyCon:
            def execute(self, sql: str, *a: Any, **kw: Any) -> Any:
                recorded_sqls.append(sql)
                return orig_exec(sql, *a, **kw)

        su.copy_parquet_atomic(_SpyCon(), "SELECT 1 AS id", tmp_path / "spy.parquet")
        tmp_name = recorded_sqls[0].split(".tmp_", 1)[1].split(".parquet", 1)[0]
        assert len(tmp_name) == 8

        fake_cur = SimpleNamespace(execute=lambda *_a: SimpleNamespace(fetchone=lambda: (3, 99)))
        assert su.count_table_rows(fake_cur, "t") == 3

        con.execute("CREATE TABLE norm_a (id INT); INSERT INTO norm_a VALUES (1)")
        con.execute("CREATE TABLE src_b (id INT); INSERT INTO src_b VALUES (2)")
        cfg_first_inc = {
            "link_mode": "dedupe_only",
            "sources": [{"name": "a", "incremental_delta": True}, {"name": "b", "incremental_delta": True}],
        }
        assert su.resolve_input_tables(con, cfg_first_inc) == {"a": "_fuse_dedupe_all"}
        assert con.execute('SELECT COUNT(*) FROM "_fuse_dedupe_all"').fetchone() == (2,)

    cache_dir = tmp_path / "tf_cache"
    cache_dir.mkdir()
    tf_pq = cache_dir / "tf_col.parquet"
    tf_pq.write_bytes(b"tf")
    unlink_flags: list[bool] = []
    orig_unlink = Path.unlink

    def _spy_unlink(self_p: Path, *, missing_ok: bool = False) -> None:
        if self_p == tf_pq:
            unlink_flags.append(missing_ok)
        orig_unlink(self_p, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _spy_unlink)
    with duckdb.connect(":memory:") as con:
        su.invalidate_tf_cache(con, cache_dir)
    assert unlink_flags == [True]


def test_w1b_replace_atomic_fsyncs_file_and_posix_parent_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify replace_atomic calls os.fsync on src before replace and fsyncs parent dir on POSIX."""
    src = tmp_path / "data.tmp"
    dst = tmp_path / "data.parquet"
    src.write_bytes(b"durable-payload")

    events: list[str] = []
    orig_fsync = os.fsync
    orig_replace = Path.replace

    def _spy_fsync(fd: int) -> None:
        events.append("fsync_file")
        orig_fsync(fd)

    def _spy_replace(self_p: Path, target: Path) -> Path:
        events.append("replace")
        return orig_replace(self_p, target)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "fsync", _spy_fsync)
    monkeypatch.setattr(Path, "replace", _spy_replace)
    su.replace_atomic(src, dst)
    assert events == ["fsync_file", "replace"]
    assert dst.read_bytes() == b"durable-payload"

    # Simulate POSIX parent-directory fsync path (safely skipped on nt).
    src2 = tmp_path / "data2.tmp"
    dst2 = tmp_path / "data2.parquet"
    src2.write_bytes(b"posix-payload")
    posix_events: list[str] = []
    closed_fds: list[int] = []
    fake_dir_fd = 987654

    def _fake_open(path: Any, flags: int) -> int:
        assert Path(path) == dst2.parent
        assert flags & os.O_RDONLY == os.O_RDONLY
        posix_events.append("open_dir")
        return fake_dir_fd

    def _spy_posix_fsync(fd: int) -> None:
        if fd == fake_dir_fd:
            posix_events.append("fsync_dir")
        else:
            posix_events.append("fsync_file")
            orig_fsync(fd)

    def _spy_posix_close(fd: int) -> None:
        closed_fds.append(fd)

    def _spy_posix_replace(self_p: Path, target: Path) -> Path:
        posix_events.append("replace")
        return orig_replace(self_p, target)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "open", _fake_open)
    monkeypatch.setattr(os, "fsync", _spy_posix_fsync)
    monkeypatch.setattr(os, "close", _spy_posix_close)
    monkeypatch.setattr(Path, "replace", _spy_posix_replace)
    su.replace_atomic(src2, dst2)
    assert posix_events == ["fsync_file", "replace", "open_dir", "fsync_dir"]
    assert closed_fds == [fake_dir_fd]
    assert dst2.read_bytes() == b"posix-payload"
