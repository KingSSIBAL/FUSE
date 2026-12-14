"""Unit tests for detect_block_skew, BlockingCache hits/invalidation, shared-SDF multi-rule counting, and space-column arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
import sqlglot
from splink import DuckDBAPI
from sqlalchemy import text

import fused_engine.blocking.counts as counts_mod
from fused_engine.blocking import (
    blocking_cache_prefix,
    blocking_rule_cache_key,
    count_comparisons,
    detect_block_skew,
    upsert_blocking_cache,
    validate_blocking_sql,
)
from fused_engine.splink_layer.settings import create_custom_blocking_rule
from fused_engine.storage.models import BlockingCache
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb
    from httpx import AsyncClient


def test_detect_block_skew_preserves_empty_arrays_to_explode(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify detect_block_skew disables explosion when arrays_to_explode=[] instead of inferring array columns."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE skew_arr (unique_id INT, city VARCHAR, tags VARCHAR[]); INSERT INTO skew_arr VALUES (1, 'NY', ['a']), (2, 'NY', ['b']), (3, 'LA', ['a']);"
    )

    no_explode = detect_block_skew(
        con,
        "skew_arr",
        {"rule_sql": "l.city = r.city AND array_has_any(l.tags, r.tags)", "arrays_to_explode": []},
        limit=5,
    )
    inferred = detect_block_skew(
        con,
        "skew_arr",
        {"rule_sql": "l.city = r.city AND array_has_any(l.tags, r.tags)", "arrays_to_explode": None},
        limit=5,
    )

    assert [(r.block_key, r.block_size) for r in no_explode] == [("NY", 2), ("LA", 1)]
    assert len(inferred) == 3
    assert all(" - " in r.block_key and r.block_size == 1 for r in inferred)


def test_detect_block_skew_and_count_comparisons_multisource_mismatched_types(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify count_comparisons and detect_block_skew succeed across sources with mismatched fixed arrays and scalar types."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE mr_a (unique_id INT, fn VARCHAR, vec DOUBLE[3], code INT); "
        "INSERT INTO mr_a VALUES (1, 'Alice', [1.0, 2.0, 3.0], 1), (2, 'Bob', [4.0, 5.0, 6.0], 2); "
        "CREATE TABLE mr_b (unique_id INT, fn VARCHAR, vec DOUBLE[4], code VARCHAR); "
        "INSERT INTO mr_b VALUES (10, 'Alice', [1.0, 2.0, 3.0, 4.0], 'x2'), (20, 'Carol', [1.0, 2.0, 3.0, 4.0], 'x3');"
    )

    counts = count_comparisons(con, ["mr_a", "mr_b"], ["l.fn = r.fn"], link_type="link_only")
    skew = detect_block_skew(con, ["mr_a", "mr_b"], "l.vec = r.vec", limit=2)

    assert counts[0].pair_count == 1
    assert skew[0].block_key == "[1.0, 2.0, 3.0, 4.0]"
    assert skew[0].block_size == 2


def test_detect_block_skew_splits_top_level_or_rules_single_and_multisource(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify detect_block_skew splits top-level OR rules, filters branch arrays, validates each branch, and sorts by (-block_size, block_key)."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE or_skew_s (unique_id INT, city VARCHAR, state VARCHAR, tags VARCHAR[]); "
        "INSERT INTO or_skew_s VALUES (1, 'NY', 'NY', ['t1']), (2, 'NY', 'CA', ['t1', 't2']), (3, 'LA', 'CA', ['t1']), (4, 'SF', 'TX', ['t2']); "
        "CREATE TABLE or_skew_a (unique_id INT, city VARCHAR, code VARCHAR); INSERT INTO or_skew_a VALUES (1, 'NY', 'C1'), (2, 'LA', 'C1'); "
        "CREATE TABLE or_skew_b (unique_id INT, city VARCHAR, code VARCHAR); INSERT INTO or_skew_b VALUES (10, 'NY', 'C2'), (20, 'NY', 'C1');"
    )

    scalar_or = detect_block_skew(con, "or_skew_s", "l.city = r.city OR l.state = r.state", limit=3)
    array_or = detect_block_skew(con, "or_skew_s", "l.city = r.city OR array_has_any(l.tags, r.tags)", limit=2)
    multi_or = detect_block_skew(
        con, ["or_skew_a", "or_skew_b"], "l.city = r.city OR l.code = r.code", limit=2, link_type="link_and_dedupe"
    )
    deduped_or = detect_block_skew(con, "or_skew_s", "l.city = r.city OR city_l = city_r OR l.city = r.city", limit=3)

    assert [(r.block_key, r.block_size) for r in scalar_or] == [("CA", 2), ("NY", 2), ("LA", 1)]
    assert [(r.block_key, r.block_size) for r in array_or] == [("t1", 3), ("NY", 2)]
    assert [(r.block_key, r.block_size) for r in multi_or] == [("C1", 3), ("NY", 3)]
    assert [(r.block_key, r.block_size) for r in deduped_or] == [("NY", 2), ("LA", 1), ("SF", 1)]
    with pytest.raises(ValueError, match="equi-join"):
        detect_block_skew(con, "or_skew_s", "l.city = r.city OR l.state > r.state")
    with pytest.raises(ValueError, match="equi-join"):
        detect_block_skew(
            con, "or_skew_s", {"rule_sql": "l.city = r.city OR array_has_any(l.tags, r.tags)", "arrays_to_explode": []}
        )


def test_blocking_normalizes_link_type_variants(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify count_comparisons, _resolve_count_uid, and detect_block_skew normalize link_type variants."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE blt_a (pk_a INT, fn VARCHAR); INSERT INTO blt_a VALUES (1, 'Alice'), (2, 'Alice'); CREATE TABLE blt_b (pk_b INT, fn VARCHAR); INSERT INTO blt_b VALUES (10, 'Alice'), (20, 'Bob');"
    )

    c_ld = count_comparisons(con, ["blt_a", "blt_b"], ["l.fn = r.fn"], link_type="link_dedupe")
    c_up = count_comparisons(con, ["blt_a", "blt_b"], ["l.fn = r.fn"], link_type="LINK_AND_DEDUPE")
    c_lo = count_comparisons(con, ["blt_a", "blt_b"], ["l.fn = r.fn"], link_type="LINK_ONLY")
    c_de = count_comparisons(con, ["blt_a", "blt_b"], ["l.fn = r.fn"], link_type="dedupe")
    sk_de = detect_block_skew(con, ["blt_a", "blt_b"], "l.fn = r.fn", limit=1, link_type="dedupe")
    sk_ld = detect_block_skew(con, ["blt_a", "blt_b"], "l.fn = r.fn", limit=1, link_type="link_dedupe")

    assert c_ld[0].pair_count == 3
    assert c_up[0].pair_count == 3
    assert c_lo[0].pair_count == 2
    assert c_de[0].pair_count == 1
    assert sk_de[0].block_key == "Alice"
    assert sk_de[0].block_size == 2
    assert sk_ld[0].block_key == "Alice"
    assert sk_ld[0].block_size == 3


def test_detect_block_skew_link_only_and_asymmetric_counts(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify detect_block_skew forwards link_type in link_only and uses count_l + count_r / max(count_l, count_r) on asymmetric rules."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE sk_lo_l (unique_id INT, fn VARCHAR); "
        "INSERT INTO sk_lo_l VALUES (1, 'OnlyL'), (2, 'OnlyL'), (3, 'OnlyL'), (4, 'Shared'); "
        "CREATE TABLE sk_lo_r (unique_id INT, fn VARCHAR, forename VARCHAR); "
        "INSERT INTO sk_lo_r VALUES (10, 'Shared', 'Shared'), (20, 'Shared', 'Shared'), (30, 'OnlyR', 'Shared'), (40, 'OnlyR', 'Shared'), (50, 'OnlyR', 'Shared');"
    )

    lo_sym = detect_block_skew(con, ["sk_lo_l", "sk_lo_r"], "l.fn = r.fn", limit=5, link_type="link_only")
    lo_asym = detect_block_skew(con, ["sk_lo_l", "sk_lo_r"], "l.fn = r.forename", limit=5, link_type="link_only")
    ld_asym = detect_block_skew(con, ["sk_lo_l", "sk_lo_r"], "l.fn = r.forename", limit=5, link_type="link_and_dedupe")

    assert [(r.block_key, r.block_size) for r in lo_sym] == [("Shared", 3)]
    assert [(r.block_key, r.block_size) for r in lo_asym] == [("Shared", 6)]
    assert [(r.block_key, r.block_size) for r in ld_asym] == [("Shared", 5)]


def test_count_comparisons_empty_sibling_tables_and_preserves_skew_cache(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify count_comparisons ignores skew-only est_pairs=None rows (T4-02) and updates est_pairs without wiping largest_block_json."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE emp_a (unique_id INT, fn VARCHAR); INSERT INTO emp_a VALUES (1, 'Alice'), (2, 'Alice'); "
        "CREATE TABLE emp_b (unique_id INT, fn VARCHAR); "
        "CREATE TABLE emp_c (unique_id INT, fn VARCHAR); INSERT INTO emp_c VALUES (10, 'Alice');"
    )
    pfx = blocking_cache_prefix(["emp_a"], "dedupe_only", None, 42, 2, con=con, store=temp_project_store)
    rule_hash, fp = blocking_rule_cache_key(pfx, "l.fn = r.fn")
    skew_payload = {"skew_estimate": 0.75, "blocks": [{"block_key": "Alice", "block_size": 2}]}
    with temp_project_store.uow() as seed_u:
        seed_u.merge(
            BlockingCache(rule_hash=rule_hash, input_fingerprint=fp, est_pairs=None, largest_block_json=skew_payload)
        )

    ld_cnt = count_comparisons(con, ["emp_a", "emp_b"], ["l.fn = r.fn"], link_type="link_and_dedupe")
    lo_two = count_comparisons(con, ["emp_a", "emp_b"], ["l.fn = r.fn"], link_type="link_only")
    lo_three = count_comparisons(con, ["emp_a", "emp_b", "emp_c"], ["l.fn = r.fn"], link_type="link_only")
    cached_cnt = count_comparisons(con, "emp_a", ["l.fn = r.fn"], link_type="dedupe_only", store=temp_project_store)
    with temp_project_store.get_sqlite_session() as sess:
        saved = sess.get(BlockingCache, rule_hash)

    assert ld_cnt[0].pair_count == 1
    assert lo_two[0].pair_count == 0
    assert lo_three[0].pair_count == 2
    assert cached_cnt[0].pair_count == 1
    assert saved is not None
    assert saved.est_pairs == 1
    assert saved.largest_block_json == skew_payload


def test_detect_block_skew_asymmetric_null_left_col_on_right_and_nested_or(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify detect_block_skew filters side-qualified asymmetric columns and nested OR branches without dropping nullable fallback rows."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE asym_l (unique_id INT, fn VARCHAR); "
        "INSERT INTO asym_l VALUES (1, 'Shared'), (2, 'Shared'), (3, NULL), (4, 'NULL'); "
        "CREATE TABLE asym_r (unique_id INT, fn VARCHAR, forename VARCHAR); "
        "INSERT INTO asym_r VALUES (10, NULL, 'Shared'), (20, NULL, 'Shared'), (30, NULL, 'Shared'), (40, NULL, 'NULL'), (50, NULL, NULL); "
        "CREATE TABLE or_and_sk (unique_id INT, city VARCHAR, state VARCHAR, country VARCHAR); "
        "INSERT INTO or_and_sk VALUES (1, 'NYC', NULL, 'US'), (2, 'NYC', NULL, 'US'), (3, NULL, 'CA', 'US'), (4, NULL, NULL, 'US');"
    )

    lo_plain = detect_block_skew(con, ["asym_l", "asym_r"], "l.fn = r.forename", limit=5, link_type="link_only")
    lo_skew = detect_block_skew(
        con, ["asym_l", "asym_r"], "substr(l.fn, 1, 6) = substr(r.forename, 1, 6)", limit=5, link_type="link_only"
    )
    ld_skew = detect_block_skew(con, ["asym_l", "asym_r"], "l.fn = r.forename", limit=5, link_type="link_and_dedupe")
    nested_or = detect_block_skew(
        con, "or_and_sk", "(l.city = r.city OR l.state = r.state) AND l.country = r.country", limit=5
    )
    unanchored_or = detect_block_skew(
        con, "or_and_sk", "(l.city = r.city OR l.state > r.state) AND l.country = r.country", limit=5
    )

    assert [(r.block_key, r.block_size) for r in lo_plain] == [("Shared", 5)]
    assert [(r.block_key, r.block_size) for r in lo_skew] == [("Shared", 5)]
    assert [(r.block_key, r.block_size) for r in ld_skew] == [("Shared", 3)]
    assert [(r.block_key, r.block_size) for r in nested_or] == [("US", 3)]
    assert [(r.block_key, r.block_size) for r in unanchored_or] == [("US", 4)]


def test_blocking_cache_single_rule_hit_explicit_uid_and_known_columns(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify pre-seeded single-rule BlockingCache read hit, explicit unique_id_col resolution, and known_columns _l/_r preservation."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ch_t (unique_id INT, fn VARCHAR); INSERT INTO ch_t VALUES (1, 'Alice'), (2, 'Alice'); "
        "CREATE TABLE uid_a (rec_key INT, fn VARCHAR); INSERT INTO uid_a VALUES (1, 'Alice'), (2, 'Alice'); "
        "CREATE TABLE uid_b (rec_key INT, fn VARCHAR); INSERT INTO uid_b VALUES (10, 'Alice'); "
        "CREATE TABLE uid_c (other_key INT, fn VARCHAR); INSERT INTO uid_c VALUES (20, 'Alice');"
    )
    pfx = blocking_cache_prefix(["ch_t"], "dedupe_only", None, 42, 2, con=con, store=temp_project_store)
    rule_hash, fp = blocking_rule_cache_key(pfx, "l.fn = r.fn")
    with temp_project_store.uow() as u:
        u.merge(BlockingCache(rule_hash=rule_hash, input_fingerprint=fp, est_pairs=99))

    with patch("fused_engine.blocking.count_splink_comparisons_from_blocking_rules") as mock_splink:
        hit_res = count_comparisons(con, "ch_t", ["l.fn = r.fn"], link_type="dedupe_only", store=temp_project_store)
    shared_uid = count_comparisons(
        con, ["uid_a", "uid_b"], ["l.fn = r.fn"], link_type="link_only", unique_id_col="rec_key"
    )
    fallback_uid = count_comparisons(
        con, ["uid_a", "uid_c"], ["l.fn = r.fn"], link_type="link_and_dedupe", unique_id_col="rec_key"
    )
    norm_known = validate_blocking_sql(
        "id_l = id_r AND code_l = 'X' AND flag_r = 'Y'", known_columns=["id", "CODE_L", "flag_r"]
    )

    mock_splink.assert_not_called()
    assert [(r.rule_id, r.pair_count, r.cumulative_pair_count) for r in hit_res] == [("rule_1", 99, 99)]
    assert shared_uid[0].pair_count == 2
    assert fallback_uid[0].pair_count == 3
    assert norm_known == "l.id = r.id AND code_l = 'X' AND flag_r = 'Y'"


def test_detect_block_skew_single_table_link_only_and_three_table_asymmetric_null_filter(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify single-table link_only returns [], Cartesian array functions fail skew validation, and 3+ tables filter asymmetric 'NULL' sentinels per table."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE sk3_a (unique_id INT, fn VARCHAR, city VARCHAR, tags VARCHAR[]); "
        "INSERT INTO sk3_a VALUES (1, 'Shared', 'NYC', ['a']), (2, 'NULL', 'NYC', ['a']), (3, 'NULL', 'NYC', ['a']), (4, 'NULL', 'NYC', ['a']); "
        "CREATE TABLE sk3_b (unique_id INT, forename VARCHAR, city VARCHAR); "
        "INSERT INTO sk3_b VALUES (10, 'Shared', 'NYC'), (20, 'NULL', 'NYC'), (30, 'NULL', 'NYC'), (40, 'NULL', 'NYC'); "
        "CREATE TABLE sk3_c (unique_id INT, fn VARCHAR, forename VARCHAR, city VARCHAR); "
        "INSERT INTO sk3_c VALUES (100, NULL, 'Shared', 'NYC'), (200, NULL, 'NULL', 'NYC');"
    )

    single_lo = detect_block_skew(con, "sk3_a", "l.city = r.city", limit=5, link_type="link_only")
    single_lk = detect_block_skew(con, ["sk3_a"], "l.city = r.city", limit=5, link_type="link")
    three_skew = detect_block_skew(con, ["sk3_a", "sk3_b", "sk3_c"], "l.fn = r.forename AND l.city = r.city", limit=5)

    assert single_lo == []
    assert single_lk == []
    assert [(r.block_key, r.block_size) for r in three_skew] == [("Shared - NYC", 2)]
    with pytest.raises(ValueError, match="equi-join"):
        detect_block_skew(con, "sk3_a", "array_has_any(l.tags || r.tags, ['a'])")


@pytest.mark.asyncio
async def test_analyse_blocking_rules_cumulative_total_possible_chart_and_arrays(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify POST /api/v1/blocking/analyse computes cumulative_pair_count, total_possible_pairs, Splink chart_spec, and registers SDFs once (PA1-A4-02)."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_cum_a (unique_id INT, city VARCHAR, zip VARCHAR, tags VARCHAR[]); INSERT INTO src_cum_a VALUES (1, 'NY', '10001', ['t1', 't2']), (2, 'NY', '10001', ['t2']), (3, 'NY', '10002', ['t1']), (4, 'LA', '90001', ['t3']);"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "cum_a"}]}
    )
    payload = {
        "rules": [
            {"id": "r_city", "rule_sql": "l.city = r.city", "enabled": True},
            {"id": "r_tags", "rule_sql": "l.tags = r.tags", "enabled": True, "arrays_to_explode": ["tags"]},
            {"id": "r_off", "rule_sql": "l.zip = r.zip", "enabled": False},
        ]
    }

    import splink.blocking_analysis as ba

    with patch.object(
        ba, "count_comparisons_from_blocking_rules", wraps=ba.count_comparisons_from_blocking_rules
    ) as spy_ba:
        empty_resp = await client.post("/api/v1/blocking/analyse", json={"rules": []})
        dis_resp = await client.post(
            "/api/v1/blocking/analyse", json={"rules": [{"id": "r_off", "rule_sql": "l.zip = r.zip", "enabled": False}]}
        )
        resp = await client.post("/api/v1/blocking/analyse", json=payload)
        assert spy_ba.call_count == 2
        spy_ba.reset_mock()
        single_hit = await client.post(
            "/api/v1/blocking/analyse",
            json={"rules": [{"id": "r_city", "rule_sql": "l.city = r.city", "enabled": True}]},
        )
        assert spy_ba.call_count == 0
        hit_spec = single_hit.json()["chart_spec"]
        assert isinstance(hit_spec, dict)
        assert hit_spec["data"]["values"][0]["cumulative_comparison_count"] == 3

    assert empty_resp.status_code == 200
    assert empty_resp.json() == {
        "results": [],
        "cumulative_pair_count": 0,
        "cached_pairs_count": 0,
        "total_possible_pairs": 0,
        "total_cartesian_pairs": 0,
        "chart_spec": None,
    }
    assert dis_resp.status_code == 200
    assert dis_resp.json()["cumulative_pair_count"] == 0
    assert dis_resp.json()["cached_pairs_count"] == 0
    assert dis_resp.json()["total_possible_pairs"] == 6
    assert dis_resp.json()["total_cartesian_pairs"] == 6
    assert dis_resp.json()["chart_spec"] is None
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_possible_pairs"] == 6
    assert body["total_cartesian_pairs"] == 6
    assert body["cumulative_pair_count"] == 3
    assert body["cached_pairs_count"] == 3
    assert [(r["rule_id"], r["pair_count"], r["cached_pairs_count"], r["skew_estimate"]) for r in body["results"]] == [
        ("r_city", 3, 3, 0.75),
        ("r_tags", 2, 2, 0.5),
        ("r_off", 0, 0, 0.0),
    ]
    spec = body["chart_spec"]
    assert isinstance(spec, dict)
    assert spec.get("mark") == "bar"
    assert len(spec["data"]["values"]) == 2
    assert spec["data"]["values"][-1]["cumulative_comparison_count"] == 3
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '\\_\\_splink\\_\\_%' ESCAPE '\\'"
        ).fetchall()
        == []
    )


@pytest.mark.asyncio
async def test_arrays_to_explode_rejects_injection_and_supports_space_columns(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify validate_arrays_to_explode rejects SQL injection/empty items with 400 and quotes space-containing columns across count/skew/analyse."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_sp_arr (unique_id INT, \"tag list\" VARCHAR[]); INSERT INTO src_sp_arr VALUES (1, ['a', 'b']), (2, ['b', 'c']), (3, ['z']);"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "sp_arr"}]}
    )

    for bad_arr in (["[1]) AS x, 1 AS y --"], ["tags; DROP TABLE src_sp_arr"], ["read_csv('x')"], [""]):
        bad_payload = [{"id": "bad_arr", "rule_sql": "l.city = r.city", "arrays_to_explode": bad_arr}]
        put_bad = await client.put("/api/v1/blocking/rules", json=bad_payload)
        ana_bad = await client.post("/api/v1/blocking/analyse", json={"rules": bad_payload})
        assert put_bad.status_code == 400
        assert put_bad.json()["code"] == "INVALID_BLOCKING_RULE"
        assert ana_bad.status_code == 400
        assert ana_bad.json()["code"] == "INVALID_BLOCKING_RULE"
        with pytest.raises(ValueError, match=r".+"):
            create_custom_blocking_rule("l.city = r.city", arrays_to_explode=bad_arr)

    sp_sql = 'len(array_intersect(l."tag list", r."tag list")) >= 1'
    rule_obj: Any = create_custom_blocking_rule(sp_sql, arrays_to_explode=['"tag list"']).get_blocking_rule("duckdb")
    compiled_rule: dict[str, Any] = dict(rule_obj.as_dict())
    cnt_res = count_comparisons(
        con, "src_sp_arr", [{"id": "r_sp", "rule_sql": sp_sql, "arrays_to_explode": ["tag list"]}]
    )
    skew_res = detect_block_skew(
        con, "src_sp_arr", {"id": "r_sp", "rule_sql": sp_sql, "arrays_to_explode": ["tag list"]}, limit=3
    )
    put_ok = await client.put(
        "/api/v1/blocking/rules", json=[{"id": "r_sp", "rule_sql": sp_sql, "arrays_to_explode": ["tag list"]}]
    )
    ana_ok = await client.post(
        "/api/v1/blocking/analyse",
        json={"rules": [{"id": "r_sp", "rule_sql": sp_sql, "arrays_to_explode": ["tag list"]}]},
    )

    assert compiled_rule["arrays_to_explode"] == ['"tag list"']
    assert compiled_rule["blocking_rule"].lower() == 'l."tag list" = r."tag list"'
    assert cnt_res[0].pair_count == 1
    assert skew_res[0].block_key == "b"
    assert skew_res[0].block_size == 2
    assert put_ok.status_code == 200
    assert put_ok.json()[0]["arrays_to_explode"] == ['"tag list"']
    assert ana_ok.status_code == 200
    assert ana_ok.json()["results"][0]["pair_count"] == 1
    assert ana_ok.json()["cumulative_pair_count"] == 1


def test_multi_rule_shared_sdfs_registers_once_for_exact_sampled_and_multisource(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify PA1-A4-02 registers input tables once across 4+ uncached rules for exact, sampled (>=2,000 rows), and multi-source modes."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE big_sh (unique_id INT, c1 INT, c2 INT, c3 INT, c4 INT); "
        "INSERT INTO big_sh SELECT i, i % 10, i % 20, i % 25, i % 50 FROM range(1, 2201) t(i); "
        "CREATE TABLE ms_sh_a (fn VARCHAR, ln VARCHAR, zip VARCHAR, city VARCHAR); INSERT INTO ms_sh_a VALUES ('A', 'S', '1', 'NY'), ('B', 'J', '2', 'LA'); "
        "CREATE TABLE ms_sh_b (fn VARCHAR, ln VARCHAR, zip VARCHAR, city VARCHAR); INSERT INTO ms_sh_b VALUES ('A', 'X', '1', 'SF'), ('C', 'J', '3', 'LA');"
    )
    four_rules = ["l.c1 = r.c1", "l.c2 = r.c2", "l.c3 = r.c3", "l.c4 = r.c4"]
    ms_rules = ["l.fn = r.fn", "l.ln = r.ln", "l.zip = r.zip", "l.city = r.city"]

    with patch.object(DuckDBAPI, "register", autospec=True, wraps=DuckDBAPI.register) as spy_reg:
        sampled_res = count_comparisons(
            con, "big_sh", four_rules, record_sample_proportion=0.25, seed=7, store=temp_project_store
        )
        assert spy_reg.call_count == 1
        assert len(sampled_res) == 4
        assert all(r.pair_count > 0 for r in sampled_res)
        spy_reg.reset_mock()
        ms_res = count_comparisons(con, ["ms_sh_a", "ms_sh_b"], ms_rules, link_type="link_and_dedupe")
        assert spy_reg.call_count == 2
        assert [(r.pair_count, r.cumulative_pair_count) for r in ms_res] == [(1, 1), (1, 2), (1, 2), (1, 2)]


@pytest.mark.asyncio
async def test_skew_transient_failure_retries_and_cache_invalidates_on_data_or_parquet_change(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify T4-02 + PA2-A4-01 + PA3-A4-03: transient skew failure retries cleanly, data/Parquet/macro edits invalidate cache, and legacy NOT NULL self-heals."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_inv (unique_id INT, k VARCHAR); INSERT INTO src_inv VALUES (1, 'A'), (2, 'B'), (3, 'C'), (4, 'D');"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "inv"}]}
    )

    with patch("fused_engine.api.routers.blocking.detect_block_skew", side_effect=RuntimeError("duckdb busy")):
        caplog.clear()
        fail_resp = await client.post(
            "/api/v1/blocking/analyse", json={"rules": [{"id": "rk", "rule_sql": "l.k = r.k"}]}
        )
    assert fail_resp.status_code == 200
    assert fail_resp.json()["results"][0]["skew_estimate"] == 0.0
    assert "Block skew detection failed" in caplog.text

    con.execute("UPDATE src_inv SET k = 'SAME';")
    upd_resp = await client.post("/api/v1/blocking/analyse", json={"rules": [{"id": "rk", "rule_sql": "l.k = r.k"}]})
    assert upd_resp.status_code == 200
    assert upd_resp.json()["results"][0] == {
        "rule_id": "rk",
        "pair_count": 6,
        "cached_pairs_count": 6,
        "skew_estimate": 1.0,
    }
    with temp_project_store.get_sqlite_session() as s_chk:
        assert s_chk.execute(text("SELECT COUNT(*) FROM blocking_cache")).scalar_one() >= 1
    temp_project_store.invalidate_normalization_artifacts()
    with temp_project_store.get_sqlite_session() as s_chk:
        assert s_chk.execute(text("SELECT COUNT(*) FROM blocking_cache")).scalar_one() == 0

    with ProjectStore(tmp_path / "disk_bc") as disk_st:
        disk_st.initialize_layout("DiskBC")
        dc = disk_st.get_duckdb_connection()
        pq = disk_st.cache_dir / "norm_p.parquet"
        dc.execute(
            f"COPY (SELECT 1 AS unique_id, 'A' AS k UNION ALL SELECT 2, 'B') TO '{pq.as_posix()}' (FORMAT PARQUET);"
        )
        dc.execute(f"CREATE VIEW norm_p AS SELECT * FROM read_parquet('{pq.as_posix()}');")
        disk_st.write_config({"sources": [{"name": "p"}], "macros": {"m1": "TRIM(x)"}})
        p1 = blocking_cache_prefix(["norm_p"], "dedupe_only", None, 42, 2, con=dc, store=disk_st)
        dc.execute(
            f"COPY (SELECT 1 AS unique_id, 'A' AS k UNION ALL SELECT 2, 'A' UNION ALL SELECT 3, 'A') TO '{pq.as_posix()}' (FORMAT PARQUET);"
        )
        p2 = blocking_cache_prefix(["norm_p"], "dedupe_only", None, 42, 2, con=dc, store=disk_st)
        disk_st.write_config({"sources": [{"name": "p"}], "macros": {"m1": "LOWER(x)"}})
        p3 = blocking_cache_prefix(["norm_p"], "dedupe_only", None, 42, 2, con=dc, store=disk_st)
        assert len({p1, p2, p3}) == 3

        with disk_st.uow() as u_leg:
            u_leg.execute(text("DROP TABLE blocking_cache"))
            u_leg.execute(
                text(
                    "CREATE TABLE blocking_cache (rule_hash VARCHAR NOT NULL PRIMARY KEY, input_fingerprint VARCHAR NOT NULL, est_pairs INTEGER NOT NULL, largest_block_json JSON, created_at DATETIME NOT NULL)"
                )
            )
        upsert_blocking_cache(
            disk_st,
            [
                BlockingCache(
                    rule_hash="h_dup", input_fingerprint="fp", est_pairs=None, largest_block_json={"skew_estimate": 0.5}
                ),
                BlockingCache(rule_hash="h_dup", input_fingerprint="fp", est_pairs=None, largest_block_json=None),
            ],
        )
        with disk_st.get_sqlite_session() as s_chk:
            healed = s_chk.get(BlockingCache, "h_dup")
            assert healed is not None
            assert healed.est_pairs is None
            assert healed.largest_block_json == {"skew_estimate": 0.5}


def test_f097_independent_multisource_reservoir_seeds_unbiased_on_aligned_tables() -> None:
    """Verify F-097: derive_table_sample_seed decorrelates multi-source reservoir sampling on aligned tables."""
    import duckdb

    from fused_engine.blocking import count_comparisons_with_records
    from fused_engine.sqlutil import derive_table_sample_seed

    assert derive_table_sample_seed(42, 0) == 42
    s1 = derive_table_sample_seed(42, 1)
    s2 = derive_table_sample_seed(42, 2)
    assert s1 != 42
    assert s2 != 42
    assert s1 != s2
    assert derive_table_sample_seed(42, 1) == s1

    con = duckdb.connect(":memory:")
    try:
        # 4,000 aligned rows in A and B where row i matches ONLY row i -> true pair count = 4,000.
        # Identical seed across A and B produces ~40,000 (10x bias at p=0.1); independent seeds estimate ~4,000.
        con.execute(
            "CREATE TABLE aligned_a AS SELECT i AS unique_id, 'k_' || CAST(i AS VARCHAR) AS k FROM range(1, 4001) t(i)"
        )
        con.execute(
            "CREATE TABLE aligned_b AS SELECT i AS unique_id, 'k_' || CAST(i AS VARCHAR) AS k FROM range(1, 4001) t(i)"
        )
        ests = [
            count_comparisons_with_records(
                con,
                {"a": "aligned_a", "b": "aligned_b"},
                ["l.k = r.k"],
                link_type="link_only",
                record_sample_proportion=0.1,
                seed=sd,
            )[0][0].pair_count
            for sd in (42, 43, 44, 45, 46)
        ]
        mean_est = sum(ests) / len(ests)
        assert 1_500 <= mean_est <= 7_500, f"Expected unbiased mean near 4000, got {mean_est} from {ests}"
    finally:
        con.close()


def test_pr43_26_multisource_3table_link_only_sampled_count_unbiased() -> None:
    """PR43-26: 3-table link_only with skewed table sizes (5, 5000, 5000) must use per-stratum Horvitz-Thompson weights."""
    import duckdb

    from fused_engine.blocking import count_comparisons

    con = duckdb.connect(":memory:")
    try:
        # True pairs: ONLY (a, b) share key 'HIT' -> exact = 5 * 5000 = 25,000; c has disjoint keys.
        con.execute("CREATE TABLE t_a AS SELECT i AS unique_id, 'HIT' AS k1, 'X' AS k2 FROM range(1, 6) t(i)")
        con.execute("CREATE TABLE t_b AS SELECT i AS unique_id, 'HIT' AS k1, 'Y' AS k2 FROM range(1, 5001) t(i)")
        con.execute("CREATE TABLE t_c AS SELECT i AS unique_id, 'MISS' AS k1, 'Z' AS k2 FROM range(1, 5001) t(i)")
        res = count_comparisons(
            con,
            {"a": "t_a", "b": "t_b", "c": "t_c"},
            ["l.k1 = r.k1", "l.k2 = r.k2"],
            link_type="link_only",
            record_sample_proportion=0.05,
            seed=42,
        )
        # Buggy global pop_pairs/smp_pairs yielded ~99,405 (~4x bias); exact HT must equal 25,000.
        assert res[0].pair_count == 25_000
        assert res[1].cumulative_pair_count == 25_000
    finally:
        con.close()


def test_pr43_36_tiny_sample_proportion_floors_sample_size_for_valid_pairs() -> None:
    """PR43-36: N=2000 with eff_prop=0.0001 must sample >=2 rows in dedupe_only instead of ns=1 -> 0 pairs."""
    import duckdb

    from fused_engine.blocking import count_comparisons

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE t2k AS SELECT i AS unique_id, 'SAME' AS k1, 'SAME' AS k2 FROM range(1, 2001) t(i)")
        res_multi = count_comparisons(
            con,
            "t2k",
            ["l.k1 = r.k1", "l.k2 = r.k2"],
            link_type="dedupe_only",
            record_sample_proportion=0.0001,
            seed=42,
        )
        assert res_multi[0].pair_count == 1_999_000
        res_single = count_comparisons(
            con, "t2k", ["l.k1 = r.k1"], link_type="dedupe_only", record_sample_proportion=0.0001, seed=42
        )
        assert res_single[0].pair_count == 1_999_000
    finally:
        con.close()


@pytest.mark.parametrize(
    ("cnts", "link_type", "expected"),
    [
        ([], "dedupe_only", 0),
        ([1], "dedupe_only", 0),
        ([5], "dedupe_only", 10),
        ([3, 4], "dedupe_only", 21),
        ([3, 4], "link_and_dedupe", 21),
        ([5], "link_only", 0),
        ([3, 4], "link_only", 12),
        ([2, 3, 5], "link_only", 31),
        ([2, 3, 5], "link", 31),
    ],
)
def test_total_pairs_from_counts_and_possible_pairs_modes(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, cnts: list[int], link_type: str, expected: int
) -> None:
    """Verify total_pairs_from_counts and compute_total_possible_pairs arithmetic across link modes and table counts."""
    from fused_engine.blocking import compute_total_possible_pairs, total_pairs_from_counts

    assert total_pairs_from_counts(cnts, link_type) == expected

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tp_a (unique_id INT); INSERT INTO tp_a SELECT i FROM range(1, 5) t(i);")
    con.execute("CREATE TABLE tp_b (unique_id INT); INSERT INTO tp_b SELECT i FROM range(1, 4) t(i);")
    con.execute("CREATE TABLE tp_c (unique_id INT); INSERT INTO tp_c SELECT i FROM range(1, 6) t(i);")

    assert compute_total_possible_pairs(con, "tp_a", "dedupe_only") == 6
    assert compute_total_possible_pairs(con, ["tp_a", "tp_b"], "dedupe_only") == 6
    assert compute_total_possible_pairs(con, ["tp_a", "tp_b"], "dedupe") == 6
    assert compute_total_possible_pairs(con, ["tp_a", "tp_b"], "link_only") == 12
    assert compute_total_possible_pairs(con, ["tp_a", "tp_b"], "link_and_dedupe") == 21
    assert compute_total_possible_pairs(con, ["tp_a", "tp_b", "tp_c"], "link_only") == 47


def test_blocking_cache_prefix_tokens_boundaries(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify blocking_cache_prefix parquet/memory/macro token paths, boundary tot=100_000, and rule key formatting."""
    import hashlib
    from types import SimpleNamespace

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tok_a (k VARCHAR); INSERT INTO tok_a VALUES ('A'), ('A');")
    con.execute("CREATE TABLE tok_b (k VARCHAR); INSERT INTO tok_b VALUES ('B'), ('B');")
    con.execute("CREATE TABLE tok_empty (k VARCHAR);")

    # BIT_XOR(hash(k)) is 0 for both tok_a and tok_b, while SUM differs -> memory token uses both row[0] and row[1].
    p_a = blocking_cache_prefix(["tok_a"], "dedupe_only", None, 42, 2, con=con)
    p_b = blocking_cache_prefix(["tok_b"], "dedupe_only", None, 42, 2, con=con)
    assert "|v=" in p_a
    assert len(p_a.split("|v=")[1]) == 16
    assert p_a != p_b
    assert "|v=" not in blocking_cache_prefix(["tok_empty"], "dedupe_only", None, 42, 0, con=con)
    assert "|v=" in blocking_cache_prefix(["tok_a"], "dedupe_only", None, 42, 100_000, con=con)
    assert "|v=" not in blocking_cache_prefix(["tok_a"], "dedupe_only", None, 42, 100_001, con=con)
    assert "|v=" not in blocking_cache_prefix(["tok_a"], "dedupe_only", None, 42, 2, con=None)
    assert blocking_cache_prefix(["tok_a"], "dedupe_only", 1.0, 42, 2, con=con) == p_a
    assert blocking_cache_prefix(["tok_a"], "dedupe_only", 0.5, 42, 2, con=con) != p_a

    cdir = tmp_path / "cache"
    sdir = tmp_path / "sources"
    cdir.mkdir()
    sdir.mkdir()
    (sdir / "p.parquet").write_bytes(b"src_bytes")
    (cdir / "raw_q.parquet").write_bytes(b"cache_bytes")

    in_mem_store = SimpleNamespace(in_memory=True, cache_dir=cdir, sources_dir=sdir)
    no_attr_store = SimpleNamespace(cache_dir=cdir, sources_dir=sdir)
    assert "|v=" not in blocking_cache_prefix(["src_p"], "dedupe_only", None, 1, 2, store=in_mem_store)
    assert "|v=" not in blocking_cache_prefix(["src_p"], "dedupe_only", None, 1, 2, store=no_attr_store)

    src_only_store = SimpleNamespace(in_memory=False, cache_dir=None, sources_dir=sdir)
    cache_only_store = SimpleNamespace(in_memory=False, cache_dir=cdir, sources_dir=None)
    assert "|v=" in blocking_cache_prefix(["src_p"], "dedupe_only", None, 1, 2, store=src_only_store)
    assert "|v=" not in blocking_cache_prefix(["src_missing"], "dedupe_only", None, 1, 2, store=src_only_store)
    assert "|v=" in blocking_cache_prefix(["raw_q"], "dedupe_only", None, 1, 2, store=cache_only_store)

    mac1 = SimpleNamespace(
        in_memory=False, cache_dir=None, sources_dir=None, read_config=lambda: {"macros": {"a": 1, "b": 2}}
    )
    mac2 = SimpleNamespace(
        in_memory=False, cache_dir=None, sources_dir=None, read_config=lambda: {"macros": {"b": 2, "a": 1}}
    )
    p_mac1 = blocking_cache_prefix(["norm_p"], "dedupe_only", None, 1, 2, store=mac1)
    assert p_mac1 == blocking_cache_prefix(["norm_p"], "dedupe_only", None, 1, 2, store=mac2)
    expected_mac_tok = "mac:" + hashlib.sha256(b'{"a": 1, "b": 2}').hexdigest()[:12]
    assert p_mac1.endswith(f"|v={hashlib.sha256(expected_mac_tok.encode()).hexdigest()[:16]}")


def test_blocking_rule_cache_key_variants() -> None:
    """Verify blocking_rule_cache_key formatting across None, empty, and non-empty arrays_to_explode."""
    h_none, fp_none = blocking_rule_cache_key("pfx", "l.a = r.a", None)
    h_empty, fp_empty = blocking_rule_cache_key("pfx", "l.a = r.a", [])
    h_arr, fp_arr = blocking_rule_cache_key("pfx", "l.a = r.a", ["", "tags"])
    assert fp_none == "pfx|l.a = r.a"
    assert fp_empty == "pfx|l.a = r.a|arr="
    assert fp_arr == "pfx|l.a = r.a|arr=tags"
    assert len({h_none, h_empty, h_arr}) == 3


def test_blocking_cache_merge_upsert_partial_hit_and_error_resilience(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify upsert_blocking_cache no-ops, batch est_pairs preservation, storage error logging, and partial multi-rule hits."""
    import logging
    from contextlib import contextmanager

    upsert_blocking_cache(None, [BlockingCache(rule_hash="x", input_fingerprint="fp", est_pairs=1)])
    upsert_blocking_cache(temp_project_store, [])

    upsert_blocking_cache(
        temp_project_store,
        [
            BlockingCache(rule_hash="h_keep", input_fingerprint="fp1", est_pairs=12, largest_block_json=None),
            BlockingCache(rule_hash="h_keep", input_fingerprint="fp2", est_pairs=None, largest_block_json={"k": 1}),
        ],
    )
    with temp_project_store.get_sqlite_session() as sess:
        row = sess.get(BlockingCache, "h_keep")
        assert row is not None
        assert row.est_pairs == 12
        assert row.largest_block_json == {"k": 1}

    class _FailingStore:
        @contextmanager
        def uow(self) -> Any:
            raise RuntimeError("sqlite unavailable")
            yield  # pragma: no cover

    with caplog.at_level(logging.DEBUG):
        upsert_blocking_cache(_FailingStore(), [BlockingCache(rule_hash="h_fail", input_fingerprint="fp", est_pairs=1)])
    assert "Skipping blocking_cache upsert due to storage error" in caplog.text

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE pc_t (unique_id INT, a VARCHAR, b VARCHAR); INSERT INTO pc_t VALUES (1,'X','Y'),(2,'X','Z');"
    )
    pfx = blocking_cache_prefix(["pc_t"], "dedupe_only", None, 42, 2, con=con, store=temp_project_store)
    h_b, fp_b = blocking_rule_cache_key(pfx, "l.b = r.b")
    upsert_blocking_cache(temp_project_store, [BlockingCache(rule_hash=h_b, input_fingerprint=fp_b, est_pairs=77)])
    res = count_comparisons(con, "pc_t", ["l.a = r.a", "l.b = r.b"], link_type="dedupe_only", store=temp_project_store)
    assert [(r.pair_count, r.cumulative_pair_count) for r in res] == [(1, 1), (77, 1)]


def test_count_comparisons_sampling_boundaries_and_validation(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify sampling boundaries (1999 vs 2000), empty/invalid inputs, and non-INT __row fallback."""
    from fused_engine.blocking import count_comparisons_with_records

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE t1999 AS SELECT i AS unique_id, 'S' AS k FROM range(1, 2000) t(i);")
    con.execute("CREATE TABLE t2000 AS SELECT i AS unique_id, 'S' AS k FROM range(1, 2001) t(i);")
    con.execute("CREATE TABLE t_empty (unique_id INT, k VARCHAR);")
    con.execute(
        "CREATE TABLE t_str_row (__row VARCHAR, k VARCHAR); INSERT INTO t_str_row VALUES ('abc', 'S'), ('def', 'S');"
    )

    with pytest.raises(ValueError, match="does not exist"):
        count_comparisons(con, "missing_tbl", ["l.a = r.a"])
    with pytest.raises(ValueError, match="empty"):
        count_comparisons(con, [], ["l.a = r.a"])
    for bad_prop in (0.0, -0.2, 1.05):
        with pytest.raises(ValueError, match="record_sample_proportion"):
            count_comparisons(con, "t1999", ["l.k = r.k"], record_sample_proportion=bad_prop)

    assert count_comparisons_with_records(con, "t1999", []) == ([], None, 0, 1.0)
    res_zero, recs_zero, tot_zero, prop_zero = count_comparisons_with_records(con, "t_empty", ["l.k = r.k"])
    assert (res_zero[0].pair_count, res_zero[0].cumulative_pair_count, recs_zero, tot_zero, prop_zero) == (
        0,
        0,
        None,
        0,
        1.0,
    )

    _, recs_1999, _, p_1999 = count_comparisons_with_records(con, "t1999", ["l.k = r.k"], record_sample_proportion=0.1)
    r_2000, recs_2000, _, p_2000 = count_comparisons_with_records(
        con, "t2000", ["l.k = r.k"], record_sample_proportion=0.1, seed=42
    )
    assert p_1999 == 1.0
    assert recs_1999 is not None
    assert not recs_1999[0].get("is_estimate", False)
    assert p_2000 == 0.1
    assert recs_2000 is not None
    assert recs_2000[0].get("is_estimate") is True
    assert r_2000[0].pair_count == 1_999_000
    assert count_comparisons(con, "t_str_row", ["l.k = r.k"])[0].pair_count == 1


def test_count_comparisons_strata_filtering_and_chart_spec(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify link_and_dedupe/equal-weight strata, small sibling pass-through, rule filtering, and chart spec building."""
    from fused_engine.blocking import ComparisonCountResult, build_blocking_chart_spec_from_counts

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE t2000_s AS SELECT i AS unique_id, 'S' AS k FROM range(1, 2001) t(i);")
    con.execute("CREATE TABLE t2_small AS SELECT i AS unique_id, 'S' AS k FROM range(1, 3) t(i);")
    con.execute("CREATE TABLE t1000_a AS SELECT i AS unique_id, 'S' AS k FROM range(1, 1001) t(i);")
    con.execute("CREATE TABLE t1000_b AS SELECT i AS unique_id, 'S' AS k FROM range(1, 1001) t(i);")
    con.execute("CREATE TABLE t1000_c AS SELECT i AS unique_id, 'S' AS k FROM range(1, 1001) t(i);")
    con.execute("CREATE TABLE t1_solo AS SELECT 1 AS unique_id, 'HIT' AS k;")
    con.execute(
        "CREATE TABLE t2k_sparse AS SELECT i AS unique_id, CASE WHEN i = 1 THEN 'HIT' ELSE 'MISS' END AS k FROM range(1, 2001) t(i);"
    )
    con.execute("CREATE TABLE flt_t (unique_id INT, a VARCHAR); INSERT INTO flt_t VALUES (1, 'X'), (2, 'X');")

    res_ld = count_comparisons(
        con, ["t2000_s", "t2_small"], ["l.k = r.k"], link_type="link_and_dedupe", record_sample_proportion=0.5, seed=42
    )
    assert res_ld[0].pair_count == 2_003_001
    res_eq3 = count_comparisons(
        con,
        ["t1000_a", "t1000_b", "t1000_c"],
        ["l.k = r.k"],
        link_type="link_only",
        record_sample_proportion=0.1,
        seed=42,
    )
    assert res_eq3[0].pair_count == 3_000_000
    res_lo1 = count_comparisons(
        con, ["t1_solo", "t2k_sparse"], ["l.k = r.k"], link_type="link_only", record_sample_proportion=0.0001, seed=42
    )
    assert res_lo1[0].pair_count in (0, 2000)

    res_flt = count_comparisons(
        con, "flt_t", [{"id": "off", "rule_sql": "l.a = r.a", "enabled": False}, "l.a = r.a", "l.no_col = r.no_col"]
    )
    assert [(r.rule_sql, r.pair_count) for r in res_flt] == [("l.a = r.a", 1)]

    assert build_blocking_chart_spec_from_counts([], total_possible_pairs=10) is None
    c_items = [ComparisonCountResult("r1", "l.a = r.a", 4, 4), ComparisonCountResult("r2", "l.b = r.b", 1, 2)]
    assert build_blocking_chart_spec_from_counts(c_items, total_possible_pairs=0) is None
    spec_est = build_blocking_chart_spec_from_counts(
        c_items, total_possible_pairs=10, record_sample_proportion=0.5, raw_records=[{"mismatch": True}]
    )
    assert spec_est is not None
    assert [
        (v["marginal_comparison_count"], v["cumulative_comparison_count"], v["is_estimate"])
        for v in spec_est["data"]["values"]
    ] == [(4, 4, True), (0, 4, True)]
    spec_exact = build_blocking_chart_spec_from_counts(
        c_items[:1], total_possible_pairs=10, record_sample_proportion=1.0
    )
    assert spec_exact is not None
    assert spec_exact["data"]["values"][0]["is_estimate"] is False


def test_count_or_rule_union_and_count_uid_resolution(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify count_or_rule_union (empty, cache hit, sampled clamp) and _resolve_count_uid id-like vs non-id columns."""
    from fused_engine.blocking import count_or_rule_union

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE oru_a (person_id INT, a VARCHAR, b VARCHAR); INSERT INTO oru_a VALUES (1,'X','P'),(2,'X','Q'),(3,'Y','Q');"
    )
    con.execute("CREATE TABLE oru_b (person_id INT, a VARCHAR, b VARCHAR);")
    con.execute("CREATE TABLE oru_2k AS SELECT i AS unique_id, 'S' AS a, 'T' AS b FROM range(1, 2001) t(i);")
    con.execute("CREATE TABLE non_id_a (tag_txt INT, k VARCHAR); INSERT INTO non_id_a VALUES (1, 'A'), (2, 'A');")
    con.execute("CREATE TABLE non_id_b (tag_txt INT, k VARCHAR); INSERT INTO non_id_b VALUES (10, 'A');")

    assert count_or_rule_union(con, "oru_a", []) == 0
    assert count_or_rule_union(con, "oru_b", ["l.a = r.a"]) == 0
    assert count_or_rule_union(con, ["oru_a", "oru_b"], ["l.a = r.a"], link_type="link_only") == 0

    assert count_or_rule_union(con, "oru_a", ["l.a = r.a", "l.b = r.b"], store=temp_project_store) == 2
    with patch("fused_engine.blocking.count_splink_comparisons_from_blocking_rules") as spy_cnt:
        assert count_or_rule_union(con, "oru_a", ["l.a = r.a", "l.b = r.b"], store=temp_project_store) == 2
    spy_cnt.assert_not_called()

    assert (
        count_or_rule_union(con, "oru_2k", ["l.a = r.a", "l.b = r.b"], record_sample_proportion=0.1, seed=42)
        == 1_999_000
    )
    with patch(
        "fused_engine.blocking.count_splink_comparisons_from_blocking_rules",
        return_value=[{"cumulative_comparison_count": -5}],
    ):
        assert count_or_rule_union(con, "oru_a", ["l.a = r.a"]) == 0

    assert count_comparisons(con, ["non_id_a", "non_id_b"], ["l.k = r.k"], link_type="link_only")[0].pair_count == 2
    assert (
        count_comparisons(
            con,
            ["non_id_a", "non_id_b"],
            ["l.k = r.k"],
            link_type="link_only",
            cfg={"unique_id_column_name": "tag_txt"},
        )[0].pair_count
        == 2
    )


def test_blocking_rules_helpers_and_skew_edge_cases(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify rules.py public helpers, non-duckdb dialect, invalid array forms, reserved-word skew, and 3-table missing col."""
    from fused_engine.blocking import (
        expand_blocking_rule,
        extract_rule_arrays,
        extract_rule_sql,
        filter_rules_for_tables,
        is_rule_enabled,
    )

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE sk_res (\"order\" INT, \"First Name\" VARCHAR); INSERT INTO sk_res VALUES (1, 'Ada'), (2, 'Ada');"
    )
    con.execute(
        "CREATE TABLE sk_m1 (unique_id INT, fn VARCHAR, city VARCHAR); INSERT INTO sk_m1 VALUES (1, 'Ada', 'NY'), (2, 'Ada', 'NY');"
    )
    con.execute(
        "CREATE TABLE sk_m2 (unique_id INT, fn VARCHAR, city VARCHAR); INSERT INTO sk_m2 VALUES (3, 'Ada', 'NY');"
    )
    con.execute("CREATE TABLE sk_m3 (unique_id INT, city VARCHAR); INSERT INTO sk_m3 VALUES (4, 'NY');")

    assert detect_block_skew(con, "sk_res", 'l."First Name" = r."First Name"', limit=0) == []
    assert detect_block_skew(con, "sk_res", {"rule_sql": 'l."First Name" = r."First Name"', "enabled": False}) == []
    sk_quoted = detect_block_skew(con, "sk_res", 'l."First Name" = r."First Name" AND l."order" IS NOT NULL', limit=2)
    assert sk_quoted[0].block_key == "Ada"
    assert sk_quoted[0].block_size == 2

    sk_rev = detect_block_skew(con, ["sk_m1", "sk_m2"], "r.fn = l.fn", limit=2, link_type="link_only")
    assert [(r.block_key, r.block_size) for r in sk_rev] == [("Ada", 3)]

    sk_miss = detect_block_skew(con, ["sk_m1", "sk_m2", "sk_m3"], "l.fn = r.fn", limit=2, link_type="link_and_dedupe")
    assert sk_miss[0].block_key == "Ada"
    assert sk_miss[0].block_size == 3

    assert validate_blocking_sql("l.a = r.a", dialect="sqlite") == "l.a = r.a"
    for bad in (
        "l.a = l.b",
        "array_has_any(l.tags)",
        "array_has_any(l.tags, l.tags)",
        "IF(list_intersect(l.tags, r.tags), 1, 0) = 1",
    ):
        with pytest.raises(ValueError, match=r".+"):
            validate_blocking_sql(bad)
    with pytest.raises(ValueError, match="forbidden"):
        validate_blocking_sql(";", dialect="sqlite")

    assert is_rule_enabled({"enabled": 0}) is True
    assert is_rule_enabled({"enabled": False}) is False
    assert extract_rule_sql({"rule_sql": "", "sql_condition": "l.a = r.a"}) == "l.a = r.a"
    assert extract_rule_sql({}) == ""
    assert extract_rule_sql(123) == "123"
    assert extract_rule_arrays({"rule_sql": "l.a = r.a"}) == []
    assert extract_rule_arrays({"rule_sql": "l.a = r.a", "arrays_to_explode": ["tags"]}) == ["tags"]

    single_keep = expand_blocking_rule({"rule_sql": "l.zip = r.zip", "arrays_to_explode": ["tags"]})
    assert single_keep == [{"blocking_rule": "l.zip = r.zip", "arrays_to_explode": ["tags"]}]
    multi_opt_out = expand_blocking_rule(
        {"rule_sql": "l.zip = r.zip OR array_has_any(l.tags, r.tags)", "arrays_to_explode": ["other"]}
    )
    assert multi_opt_out[1] == {"blocking_rule": "ARRAY_HAS_ANY(l.tags, r.tags)", "arrays_to_explode": []}

    assert filter_rules_for_tables(con, [], ["l.fn = r.fn"]) == ["l.fn = r.fn"]
    assert filter_rules_for_tables(con, ["sk_m1"], []) == []
    assert filter_rules_for_tables(con, ["no_such_tbl"], ["l.fn = r.fn"]) == ["l.fn = r.fn"]
    assert filter_rules_for_tables(con, ["sk_m1"], ["l.missing = r.missing"]) == ["l.missing = r.missing"]
    assert filter_rules_for_tables(con, ["sk_m1"], ["l.fn = r.fn", "l.missing = r.missing"]) == ["l.fn = r.fn"]


def test_counts_and_cache_remaining_branches(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify multi-stratum is_estimate, fractional link_only HT ratio, empty describe_cols, empty macros, and short/negative mock results."""
    from types import SimpleNamespace

    from fused_engine.blocking import count_comparisons_with_records

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE t2001_s AS SELECT i AS unique_id, 'S' AS k, 'Z' AS k2 FROM range(1, 2002) t(i);")
    con.execute("CREATE TABLE t3_small AS SELECT i AS unique_id, 'S' AS k, 'Z' AS k2 FROM range(1, 4) t(i);")
    con.execute("CREATE TABLE t7_a AS SELECT i AS unique_id, 'HIT' AS k FROM range(1, 8) t(i);")
    con.execute("CREATE TABLE t2001_b AS SELECT i AS unique_id, 'HIT' AS k FROM range(1, 2002) t(i);")

    # Multi-stratum link_and_dedupe records metadata + non-integer pop/smp ratio
    res_ms, recs_ms, tot_ms, prop_ms = count_comparisons_with_records(
        con,
        ["t2001_s", "t3_small"],
        ["l.k = r.k", "l.k2 = r.k2"],
        link_type="link_and_dedupe",
        record_sample_proportion=0.5,
        seed=42,
    )
    assert tot_ms == 2004
    assert prop_ms == 0.5
    assert recs_ms is not None
    assert recs_ms[0]["is_estimate"] is True
    assert recs_ms[0]["total_possible_comparison_count"] == 2_007_006
    assert res_ms[0].pair_count == 2_007_006
    assert res_ms[1].cumulative_pair_count == 2_007_006

    # Non-integer link_only HT ratio (7 * 2001 / 100 = 140.07 -> 14007, not 14000)
    res_lo_frac = count_comparisons(
        con, ["t7_a", "t2001_b"], ["l.k = r.k"], link_type="link_only", record_sample_proportion=0.05, seed=42
    )
    assert res_lo_frac[0].pair_count == 14_007

    # synth_uid when tables already contain source_dataset and __fuse_uid
    con.execute(
        "CREATE TABLE su_a (source_dataset VARCHAR, __fuse_uid BIGINT, fn VARCHAR); INSERT INTO su_a VALUES ('x', 99, 'Ada'), ('x', 100, 'Ada');"
    )
    con.execute("CREATE TABLE su_b (fn VARCHAR); INSERT INTO su_b VALUES ('Ada');")
    assert count_comparisons(con, ["su_a", "su_b"], ["l.fn = r.fn"], link_type="link_only")[0].pair_count == 2

    # Empty macros dict + missing table memory token fallback
    mac_empty = SimpleNamespace(in_memory=False, cache_dir=None, sources_dir=None, read_config=lambda: {"macros": {}})
    assert "|v=" not in blocking_cache_prefix(["norm_none"], "dedupe_only", None, 1, 2, con=con, store=mac_empty)

    # Multi-rule cache hit on rule 0 + miss on rule 1, plus short/negative/clamped mock returns
    con.execute(
        "CREATE TABLE mr_c (unique_id INT, a VARCHAR, b VARCHAR); INSERT INTO mr_c VALUES (1, 'X', 'Y'), (2, 'X', 'Y');"
    )
    res_r0 = count_comparisons(con, "mr_c", ["l.a = r.a"], store=temp_project_store)
    assert res_r0[0].pair_count == 1
    res_r01 = count_comparisons(con, "mr_c", ["l.a = r.a", "l.b = r.b"], store=temp_project_store)
    assert [(r.pair_count, r.cumulative_pair_count) for r in res_r01] == [(1, 1), (1, 1)]

    with patch(
        "fused_engine.blocking.count_splink_comparisons_from_blocking_rules",
        return_value=[{"marginal_comparison_count": -3, "cumulative_comparison_count": -2}],
    ):
        neg = count_comparisons(con, "mr_c", ["l.a = r.a", "l.b = r.b"])
    assert [(r.pair_count, r.cumulative_pair_count) for r in neg] == [(0, 0), (0, 0)]

    # Missing marginal_comparison_count falls back to cum on i=0, and i=1 reads miss_recs cumulative_comparison_count
    with patch(
        "fused_engine.blocking.count_splink_comparisons_from_blocking_rules",
        side_effect=[
            [{"cumulative_comparison_count": 5}, {"cumulative_comparison_count": 8}],
            [{"cumulative_comparison_count": 3}],
        ],
    ):
        fb = count_comparisons(con, "mr_c", ["l.a = r.a", "l.b = r.b"])
    assert [(r.pair_count, r.cumulative_pair_count) for r in fb] == [(5, 5), (3, 8)]

    # Sampled multi-rule clamp caps both i=0 and i=1 at max_pairs
    with patch(
        "fused_engine.blocking.count_splink_comparisons_from_blocking_rules",
        return_value=[{"cumulative_comparison_count": 9_999_999}, {"cumulative_comparison_count": 9_999_999}],
    ):
        clamped_multi = count_comparisons(con, "t2001_s", ["l.k = r.k", "l.k2 = r.k2"], record_sample_proportion=0.1)
    max_2001 = 2001 * 2000 // 2
    assert [(r.pair_count, r.cumulative_pair_count) for r in clamped_multi] == [
        (max_2001, max_2001),
        (max_2001, max_2001),
    ]


def test_rules_and_skew_remaining_branches(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify syntax-error SQL, get_blocking_rule fallback, OR/tie-break skew, and dedupe_only multi-table skew."""
    from types import SimpleNamespace

    from fused_engine.blocking import extract_rule_sql

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE sk_t1 (unique_id INT, city VARCHAR, state VARCHAR, country VARCHAR); "
        "INSERT INTO sk_t1 VALUES (1, 'B', NULL, 'US'), (2, 'B', NULL, 'US'), (3, 'A', 'CA', 'US'), (4, 'A', NULL, 'US');"
    )
    con.execute(
        "CREATE TABLE sk_t2 (unique_id INT, city VARCHAR, state VARCHAR); INSERT INTO sk_t2 VALUES (10, 'Z', 'TX'), (20, 'Z', 'TX'), (30, 'Z', 'TX');"
    )

    with pytest.raises(ValueError, match="Invalid SQL syntax"):
        validate_blocking_sql("l.a = (")
    with pytest.raises(ValueError, match="Invalid SQL syntax"):
        validate_blocking_sql("l.a = (", dialect="sqlite")
    with pytest.raises(ValueError, match=r"XOR|equi-join|Invalid|explicit length"):
        validate_blocking_sql("l.a = r.a AND (list_intersect(l.tags, r.tags) XOR TRUE)", dialect="mysql")

    class _DummyRule:
        def __init__(self, sql: str) -> None:
            self._sql = sql

        def get_blocking_rule(self, dialect: str) -> Any:
            return SimpleNamespace(blocking_rule_sql=self._sql)

        def __str__(self) -> str:
            return "fallback_rule_str"

    assert extract_rule_sql(_DummyRule("l.x = r.x")) == "l.x = r.x"
    assert extract_rule_sql(_DummyRule("")) == "fallback_rule_str"

    # Tie-break ascending by block_key when block_size is equal ('A' size 2 before 'B' size 2), plus limit=1 slicing
    tied = detect_block_skew(con, "sk_t1", "l.city = r.city", limit=1)
    assert [(r.block_key, r.block_size) for r in tied] == [("A", 2)]

    # dedupe_only ignores sk_t2 (where 'Z' has size 3)
    de_only = detect_block_skew(con, ["sk_t1", "sk_t2"], "l.city = r.city", limit=2, link_type="dedupe_only")
    assert [(r.block_key, r.block_size) for r in de_only] == [("A", 2), ("B", 2)]

    # Invalid / unparseable / bare list_intersect rules in detect_block_skew
    for bad_sk in ("", "l.a = (", "list_intersect(l.tags, r.tags)"):
        with pytest.raises(ValueError, match=r"equi-join|invalid"):
            detect_block_skew(con, "sk_t1", bad_sk)

    # Multi-table partial OR where left table lacks state column
    con.execute(
        "CREATE TABLE sk_l_only_city (unique_id INT, city VARCHAR); INSERT INTO sk_l_only_city VALUES (1, 'NY'), (2, NULL);"
    )
    part_or = detect_block_skew(
        con, ["sk_l_only_city", "sk_t2"], "l.city = r.city OR l.state = r.state", limit=3, link_type="link_and_dedupe"
    )
    assert [(r.block_key, r.block_size) for r in part_or] == [("TX", 3), ("Z", 3), ("NY", 1)]


def test_cache_prefix_parquet_memory_upserts_and_total_pairs(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Kill parquet/memory token, keyword-only, upsert no-op, exc_info, and total_pairs_from_counts mutants in cache.py."""
    import hashlib
    import logging
    from contextlib import contextmanager
    from types import SimpleNamespace

    from fused_engine.blocking import total_pairs_from_counts

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tok_ab (k VARCHAR); INSERT INTO tok_ab VALUES ('A'), ('B');")
    con.execute("CREATE TABLE tok_one (k VARCHAR); INSERT INTO tok_one VALUES ('A');")

    cdir = tmp_path / "c_only"
    sdir = tmp_path / "s_only"
    cdir.mkdir()
    sdir.mkdir()
    (cdir / "norm_p.parquet").write_bytes(b"norm_bytes_1234")
    (sdir / "p.parquet").write_bytes(b"src_b")
    disk_st = SimpleNamespace(in_memory=False, cache_dir=cdir, sources_dir=sdir)
    c_only_st = SimpleNamespace(in_memory=False, cache_dir=cdir, sources_dir=None)
    assert "|v=" in blocking_cache_prefix(["norm_p"], "dedupe_only", None, 42, 2, con=None, store=c_only_st)
    assert blocking_cache_prefix(["norm_p"], "dedupe_only", None, 42, 2, con=None, store=disk_st) != (
        blocking_cache_prefix(["src_p"], "dedupe_only", None, 42, 2, con=None, store=disk_st)
    )

    assert "|v=" not in blocking_cache_prefix(["tok_ab"], "dedupe_only", None, 42, -1, con=con)
    assert "|v=" in blocking_cache_prefix(["tok_one"], "dedupe_only", None, 42, 1, con=con)
    row = con.execute(
        "SELECT COALESCE(SUM(CAST((hash(k)) >> 12 AS UBIGINT)), 0), COALESCE(BIT_XOR(CAST(hash(k) AS UBIGINT)), 0) FROM tok_ab"
    ).fetchone()
    assert row is not None
    expected_v = hashlib.sha256(f"mem:{row[0]}:{row[1]}".encode()).hexdigest()[:16]
    p_kw = blocking_cache_prefix(["tok_ab"], "dedupe_only", 1.5, 42, tot=2, con=con)
    assert p_kw.endswith(f"|v={expected_v}")
    assert p_kw == blocking_cache_prefix(["tok_ab"], "dedupe_only", None, 42, 2, con=con)

    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        upsert_blocking_cache(None, [BlockingCache(rule_hash="h_none", input_fingerprint="fp", est_pairs=1)])
        assert "Skipping blocking_cache upsert" not in caplog.text

        class _ErrStore:
            @contextmanager
            def uow(self) -> Any:
                raise RuntimeError("boom")
                yield  # pragma: no cover

        upsert_blocking_cache(_ErrStore(), [BlockingCache(rule_hash="h_err", input_fingerprint="fp", est_pairs=1)])
    assert any(r.exc_info is not None for r in caplog.records if "Skipping blocking_cache upsert" in r.message)

    assert total_pairs_from_counts([0, 0], "link_only") == 0
    assert total_pairs_from_counts([-1, 2], "link_only") == 0
    assert type(total_pairs_from_counts([3, 4], "link_only")) is int
    assert type(total_pairs_from_counts([3], "dedupe_only")) is int


def test_cache_resolve_cfg_map_and_seed_precedence(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Kill _resolve_cfg_map precedence and Mapping check mutants in blocking/cache.py."""
    from types import SimpleNamespace

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE cfg_t (unique_id INT, a VARCHAR); INSERT INTO cfg_t VALUES (1, 'X'), (2, 'X');")

    seed_store = ProjectStore(temp_project_store.project_dir / "sub_seed")
    with seed_store:
        seed_store.initialize_layout("SeedTest")
        seed_store.write_config({"seed": 777})
        count_comparisons(con, "cfg_t", ["l.a = r.a"], store=seed_store)
        with seed_store.get_sqlite_session() as s1:
            fps = [r.input_fingerprint for r in s1.query(BlockingCache).all()]
        assert any("|777|" in fp for fp in fps)

        count_comparisons(con, "cfg_t", ["l.a = r.a"], cfg={"seed": 888}, store=seed_store)
        with seed_store.get_sqlite_session() as s2:
            fps2 = [r.input_fingerprint for r in s2.query(BlockingCache).all()]
        assert any("|888|" in fp for fp in fps2)

    bad_cfg_store = SimpleNamespace(read_config=lambda: "not_a_mapping")
    assert count_comparisons(con, "cfg_t", ["l.a = r.a"], store=bad_cfg_store)[0].pair_count == 1
    assert count_comparisons(con, "cfg_t", ["l.a = r.a"], cfg="not_a_mapping")[0].pair_count == 1


def test_counts_ctx_sampling_min_ns_and_strata_weights(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill context prep, min_ns, strata HT arithmetic, abs_tol, and cleanup mutants in blocking/counts.py."""
    from fused_engine.blocking import count_comparisons_with_records

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE c_sm (unique_id INT, fn VARCHAR); INSERT INTO c_sm VALUES (1, 'A'), (2, 'A'); "
        "CREATE TABLE c_bg (unique_id INT, fn VARCHAR); INSERT INTO c_bg SELECT i, 'A' FROM range(1, 11) t(i); "
        "CREATE TABLE c_dup (unique_id INT, fn VARCHAR); INSERT INTO c_dup VALUES (1, 'A'), (1, 'A'); "
        "CREATE TABLE c_emp (other_id INT, fn VARCHAR); "
        "CREATE TABLE c_1s (unique_id INT, k VARCHAR); INSERT INTO c_1s VALUES (1, 'HIT'); "
        "CREATE TABLE c_2s (unique_id INT, k VARCHAR); INSERT INTO c_2s VALUES (1, 'HIT'), (2, 'HIT'); "
        "CREATE TABLE c_2k_s AS SELECT i AS unique_id, CASE WHEN i <= 500 THEN 'HIT' ELSE 'MISS' END AS k FROM range(1, 2001) t(i); "
        "CREATE TABLE c_2k_sp AS SELECT i AS unique_id, CASE WHEN i <= 1000 THEN 'A' ELSE 'B' END AS k FROM range(1, 2001) t(i); "
        "CREATE TABLE c_2k_h AS SELECT i AS unique_id, 'HIT' AS k FROM range(1, 2001) t(i); "
        "CREATE TABLE c_2k_m AS SELECT i AS unique_id, 'MISS_' || i::VARCHAR AS k FROM range(1, 2001) t(i); "
        "CREATE TABLE c_20 AS SELECT i AS unique_id, CASE WHEN i <= 10 THEN 'HIT' ELSE 'U_' || i::VARCHAR END AS k FROM range(1, 21) t(i); "
        "CREATE TABLE c_2k_p AS SELECT i AS unique_id, CASE WHEN i <= 200 THEN 'HIT' ELSE 'U_' || i::VARCHAR END AS k FROM range(1, 2001) t(i); "
        "CREATE TABLE c_100 AS SELECT i AS unique_id, 'HIT' AS k FROM range(1, 101) t(i); "
        "CREATE TABLE c_1001 AS SELECT i AS unique_id, 'HIT' AS k FROM range(1, 1002) t(i);"
    )

    de_res, _, de_tot, _ = count_comparisons_with_records(
        con, ["c_sm", "c_bg"], ["l.fn = r.fn"], link_type="dedupe_only"
    )
    assert (de_tot, de_res[0].pair_count) == (2, 1)
    assert count_comparisons(con, ["c_dup", "c_emp"], ["l.fn = r.fn"], link_type="link_and_dedupe")[0].pair_count == 0
    assert [(r.rule_id, r.pair_count) for r in count_comparisons(con, "c_sm", ["fn_l = fn_r", "no_l = no_r"])] == [
        ("rule_1", 1)
    ]

    assert (
        count_comparisons(
            con, ["c_1s", "c_2k_s"], ["l.k = r.k"], link_type="link_only", record_sample_proportion=0.0001, seed=12
        )[0].pair_count
        == 0
    )
    assert (
        count_comparisons(
            con, "c_2k_sp", ["l.k = r.k"], link_type="dedupe_only", record_sample_proportion=0.0001, seed=1
        )[0].pair_count
        == 1_999_000
    )
    assert (
        count_comparisons(
            con,
            ["c_2s", "c_2k_h", "c_2k_m"],
            ["l.k = r.k"],
            link_type="link_only",
            record_sample_proportion=0.0005,
            seed=42,
        )[0].pair_count
        == 4_000
    )
    assert (
        count_comparisons(
            con, ["c_1s", "c_2k_m"], ["l.k = r.k"], link_type="link_and_dedupe", record_sample_proportion=0.5, seed=42
        )[0].pair_count
        == 0
    )
    assert (
        count_comparisons(
            con, ["c_20", "c_2k_m"], ["l.k = r.k"], link_type="link_and_dedupe", record_sample_proportion=0.5, seed=42
        )[0].pair_count
        == 42
    )
    assert (
        count_comparisons(con, "c_2k_p", ["l.k = r.k"], link_type="dedupe_only", record_sample_proportion=0.5, seed=42)[
            0
        ].pair_count
        == 23_556
    )
    assert (
        count_comparisons(
            con,
            ["c_100", "c_2k_s", "c_1001"],
            ["l.k = r.k"],
            link_type="link_only",
            record_sample_proportion=0.25,
            seed=42,
        )[0].pair_count
        == 650_600
    )


def test_counts_synth_uid_scale_records_and_cleanup_edges(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill _synth_fuse_uid_expr, _register_shared_count_sdfs, _scale_count_records, and temp-cleanup mutants."""
    from fused_engine.blocking import count_comparisons_with_records

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE su_row (__aa_col INT, __ROW INT, fn VARCHAR); INSERT INTO su_row VALUES (1, 1, 'Ada'), (2, 1, 'Ada'); "
        "CREATE TABLE su_e (fn VARCHAR); INSERT INTO su_e VALUES ('Bob'); "
        "CREATE TABLE su_empty_e (fn VARCHAR); "
        "CREATE TABLE su_aa_1 (aa_uid INT, fn VARCHAR); INSERT INTO su_aa_1 VALUES (1, 'Ada'), (1, 'Ada'); "
        "CREATE TABLE su_aa_2 (aa_uid INT, fn VARCHAR); INSERT INTO su_aa_2 VALUES (2, 'Ada'); "
        "CREATE TABLE su_00_1 (\"00_uid\" INT, fn VARCHAR); INSERT INTO su_00_1 VALUES (1, 'Ada'), (1, 'Ada'); "
        "CREATE TABLE su_00_2 (\"00_uid\" INT, fn VARCHAR); INSERT INTO su_00_2 VALUES (2, 'Ada'); "
        "CREATE TABLE su_f1 (__fuse_uid INT, fn VARCHAR); INSERT INTO su_f1 VALUES (1, 'Ada'), (1, 'Ada'); "
        "CREATE TABLE su_f2 (__fuse_uid INT, fn VARCHAR); INSERT INTO su_f2 VALUES (2, 'Ada'); "
        "CREATE TABLE su_src1 (source_dataset VARCHAR, __fuse_uid BIGINT); INSERT INTO su_src1 VALUES ('s1', 1), ('s1', 2); "
        "CREATE TABLE su_src2 (source_dataset VARCHAR); INSERT INTO su_src2 VALUES ('s2'); "
        "CREATE TABLE su_one (a_col INT, id INT, z_col INT, fn VARCHAR); INSERT INTO su_one VALUES (1, 1, 1, 'Ada'), (1, 2, 1, 'Ada'); "
        "CREATE TABLE t1999_2r AS SELECT i AS unique_id, 'S' AS k, 'Z' AS k2 FROM range(1, 2000) t(i); "
        "CREATE TABLE t2k_z AS SELECT i AS unique_id, i::VARCHAR AS k, 'Z' || i::VARCHAR AS k2 FROM range(1, 2001) t(i);"
    )

    assert (
        count_comparisons(con, ["su_row", "su_e"], ["l.fn = r.fn", "l.fn = r.fn"], link_type="link_and_dedupe")[
            0
        ].pair_count
        == 0
    )
    assert (
        count_comparisons(
            con, ["su_aa_1", "su_aa_2"], ["l.fn = r.fn"], link_type="link_and_dedupe", unique_id_col="aa_uid"
        )[0].pair_count
        == 2
    )
    assert (
        count_comparisons(
            con, ["su_00_1", "su_00_2"], ["l.fn = r.fn"], link_type="link_and_dedupe", unique_id_col="00_uid"
        )[0].pair_count
        == 2
    )
    assert (
        count_comparisons(
            con, ["su_f1", "su_f2"], ["l.fn = r.fn"], link_type="link_and_dedupe", unique_id_col="__FUSE_UID"
        )[0].pair_count
        == 3
    )
    assert (
        count_comparisons(
            con,
            ["su_src1", "su_src2"],
            ["l.source_dataset = r.source_dataset", "l.source_dataset = r.source_dataset"],
            link_type="link_only",
        )[0].pair_count
        == 0
    )
    assert count_comparisons(con, "su_one", ["l.fn = r.fn"], unique_id_col="ID")[0].pair_count == 1
    assert (
        count_comparisons(con, ["su_aa_1", "su_aa_2"], ["l.fn = r.fn", "l.aa_uid = r.aa_uid"], link_type="link")[
            0
        ].pair_count
        == 2
    )
    assert (
        count_comparisons(
            con, ["su_aa_1", "su_empty_e"], ["l.fn = r.fn", "l.aa_uid = r.aa_uid"], link_type="link_and_dedupe"
        )[0].pair_count
        == 0
    )

    _, recs_1999, _, _ = count_comparisons_with_records(
        con, "t1999_2r", ["l.k = r.k", "l.k2 = r.k2"], record_sample_proportion=0.1
    )
    assert recs_1999 is not None
    assert recs_1999[0]["is_estimate"] is False

    res_zero = count_comparisons(con, "t2k_z", ["l.k = r.k", "l.k2 = r.k2"], record_sample_proportion=0.5, seed=42)
    assert [(r.pair_count, r.cumulative_pair_count) for r in res_zero] == [(0, 0), (0, 0)]
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '\\_fuse\\_ba\\_%' ESCAPE '\\' OR table_name LIKE '\\_fuse\\_bcnt\\_%' ESCAPE '\\'"
        ).fetchall()
        == []
    )


def test_counts_or_union_chart_spec_and_mock_fallbacks(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Kill _run_count_queries, count_or_rule_union, cache-hit clamping, and build_blocking_chart_spec_from_counts mutants."""
    from fused_engine.blocking import ComparisonCountResult, build_blocking_chart_spec_from_counts, count_or_rule_union

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE mock_t (unique_id INT, a VARCHAR, b VARCHAR, c VARCHAR, tags VARCHAR[]); "
        "INSERT INTO mock_t VALUES (1, 'A', 'B', 'C', ['x']), (2, 'A', 'B', 'C', ['x']); "
        "CREATE TABLE oru_1 (unique_id INT, a VARCHAR); INSERT INTO oru_1 VALUES (1, 'X'), (2, 'Y'); "
        "CREATE TABLE oru_2 (unique_id INT, a VARCHAR); INSERT INTO oru_2 VALUES (10, 'X'); "
        "CREATE TABLE oru_2k2 AS SELECT i AS unique_id, 'S' AS a FROM range(1, 2001) t(i); "
        "CREATE TABLE sk_a AS SELECT i AS unique_id, 'HIT' AS k1, 'X' AS k2 FROM range(1, 6) t(i); "
        "CREATE TABLE sk_b AS SELECT i AS unique_id, 'HIT' AS k1, 'Y' AS k2 FROM range(1, 5001) t(i); "
        "CREATE TABLE sk_c AS SELECT i AS unique_id, 'MISS' AS k1, 'Z' AS k2 FROM range(1, 5001) t(i);"
    )

    seen_rules: list[Any] = []

    def _rec_fn(_con: Any, _tbls: Any, rules: Any, **_kw: Any) -> list[dict[str, Any]]:
        seen_rules.append(rules)
        return [{"marginal_comparison_count": 1, "cumulative_comparison_count": 1}]

    with patch("fused_engine.blocking.count_splink_comparisons_from_blocking_rules", side_effect=_rec_fn):
        count_comparisons(
            con, "mock_t", [{"rule_sql": "l.a = r.a"}, {"rule_sql": "l.tags = r.tags", "arrays_to_explode": ["tags"]}]
        )
    assert seen_rules[1] == [{"blocking_rule": "l.tags = r.tags", "arrays_to_explode": ["tags"]}]

    with patch(
        "fused_engine.blocking.count_splink_comparisons_from_blocking_rules",
        side_effect=[[{"marginal_comparison_count": 3, "cumulative_comparison_count": 5}], [], []],
    ):
        short_res = count_comparisons(con, "mock_t", ["l.a = r.a", "l.b = r.b", "l.c = r.c"])
    assert [(r.pair_count, r.cumulative_pair_count) for r in short_res] == [(3, 5), (0, 0), (0, 0)]

    with patch(
        "fused_engine.blocking.count_splink_comparisons_from_blocking_rules",
        side_effect=[
            [{"marginal_comparison_count": 1, "cumulative_comparison_count": 1}, {"cumulative_comparison_count": 5}],
            [],
        ],
    ):
        miss_empty = count_comparisons(con, "mock_t", ["l.a = r.a", "l.b = r.b"])
    assert [(r.pair_count, r.cumulative_pair_count) for r in miss_empty] == [(1, 1), (0, 5)]

    with patch("fused_engine.blocking.count_splink_comparisons_from_blocking_rules") as spy_empty:
        assert count_or_rule_union(con, "oru_1", []) == 0
    spy_empty.assert_not_called()

    assert count_or_rule_union(con, ["oru_1", "oru_2"], ["l.a = r.a"], link_type="link_only") == 1
    assert count_or_rule_union(con, "mock_t", [{"rule_sql": "l.tags = r.tags", "arrays_to_explode": ["tags"]}]) == 1
    assert (
        count_or_rule_union(
            con,
            ["sk_a", "sk_b", "sk_c"],
            ["l.k1 = r.k1", "l.k2 = r.k2"],
            link_type="link_only",
            record_sample_proportion=0.05,
            seed=42,
        )
        == 25_000
    )

    with patch(
        "fused_engine.blocking.count_splink_comparisons_from_blocking_rules",
        return_value=[{"cumulative_comparison_count": 999}],
    ):
        assert count_or_rule_union(con, "oru_1", ["l.a = r.a"]) == 999
    with patch(
        "fused_engine.blocking.count_splink_comparisons_from_blocking_rules",
        return_value=[{"cumulative_comparison_count": 9_999_999}],
    ):
        assert count_or_rule_union(con, "oru_2k2", ["l.a = r.a"], record_sample_proportion=0.1) == 1_999_000
    with patch("fused_engine.blocking.count_splink_comparisons_from_blocking_rules", return_value=[]):
        assert count_or_rule_union(con, "oru_1", ["l.a = r.a"]) == 0

    pfx = blocking_cache_prefix(["oru_2k2"], "dedupe_only", 0.1, 42, 2000, con=con, store=temp_project_store)
    h_ov, fp_ov = blocking_rule_cache_key(pfx, "l.a = r.a")
    upsert_blocking_cache(
        temp_project_store, [BlockingCache(rule_hash=h_ov, input_fingerprint=fp_ov, est_pairs=9_999_999)]
    )
    hit_clamped = count_comparisons(
        con, "oru_2k2", ["a_l = a_r"], record_sample_proportion=0.1, store=temp_project_store
    )
    assert (hit_clamped[0].rule_sql, hit_clamped[0].pair_count) == ("a_l = a_r", 1_999_000)

    c_items = [ComparisonCountResult("r1", "l.a = r.a", 3, 3), ComparisonCountResult("r2", "l.b = r.b", 2, 5)]
    spec_def = build_blocking_chart_spec_from_counts(counts=c_items, total_possible_pairs=10)
    assert spec_def is not None
    assert spec_def["data"]["values"][0]["is_estimate"] is False
    assert spec_def["data"]["values"][0]["record_sample_proportion"] == 1.0
    assert spec_def["data"]["values"][1]["marginal_comparison_count"] == 2
    assert build_blocking_chart_spec_from_counts(c_items, total_possible_pairs=-1) is None
    assert build_blocking_chart_spec_from_counts(c_items[:1], total_possible_pairs=1) is not None
    spec_ge = build_blocking_chart_spec_from_counts(
        c_items, total_possible_pairs=10, record_sample_proportion=1.5, raw_records=[{"x": 1}, {"x": 2}, {"x": 3}]
    )
    assert spec_ge is not None
    assert spec_ge["data"]["values"][0]["is_estimate"] is False
    big_cnts = [ComparisonCountResult(f"r{i}", "l.a = r.a", 1, i + 1) for i in range(260)]
    big_raw = [{"blocking_rule": "raw_tag", "marginal_comparison_count": 1, "cumulative_comparison_count": 1}] * 260
    spec_260 = build_blocking_chart_spec_from_counts(big_cnts, total_possible_pairs=300, raw_records=big_raw)
    assert spec_260 is not None
    assert spec_260["data"]["values"][0]["blocking_rule"] == "raw_tag"


def test_detect_block_skew_asymmetric_or_and_cleanup(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill _expr_valid_sql, _tree_skew_where, _build_skew_where, and detect_block_skew mutants in counts.py."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE sk_1col (city VARCHAR); INSERT INTO sk_1col VALUES ('NY'), ('NY'), (NULL), (NULL), (NULL); "
        "CREATE TABLE s2 (unique_id INT, k VARCHAR); INSERT INTO s2 VALUES (1, 'K1'), (2, 'K1'); "
        "CREATE TABLE sk_asym1 (unique_id INT, fn VARCHAR, forename VARCHAR); "
        "INSERT INTO sk_asym1 VALUES (1, 'A', NULL), (2, 'A', NULL); "
        "INSERT INTO sk_asym1 SELECT i, 'NULL', 'B' FROM range(10, 20) t(i); "
        "CREATE TABLE sk_asym2 (unique_id INT, fn VARCHAR, forename VARCHAR); "
        "INSERT INTO sk_asym2 VALUES (10, NULL, 'A'), (20, NULL, 'A'); "
        "INSERT INTO sk_asym2 SELECT i, 'B', 'NULL' FROM range(30, 40) t(i); "
        "CREATE TABLE sk_1asym (unique_id INT, fn VARCHAR, forename VARCHAR); "
        "INSERT INTO sk_1asym VALUES (1, 'A', NULL), (2, 'A', NULL), (3, NULL, 'A'); "
        "CREATE TABLE sk_ld1 (unique_id INT, fn VARCHAR); INSERT INTO sk_ld1 VALUES (1, 'NULL'), (2, 'NULL'), (3, 'NULL'); "
        "CREATE TABLE sk_ld2 (unique_id INT, forename VARCHAR); INSERT INTO sk_ld2 VALUES (10, 'Shared'); "
        "CREATE TABLE sk_or_l (unique_id INT, city VARCHAR, state VARCHAR); INSERT INTO sk_or_l VALUES (1, 'NY', 'CA'), (2, 'NY', 'CA'); "
        "CREATE TABLE sk_or_r (unique_id INT, city VARCHAR, state VARCHAR, missing VARCHAR); INSERT INTO sk_or_r VALUES (10, 'NY', 'CA', 'M'); "
        "CREATE TABLE sk_4a (unique_id INT, fn VARCHAR, forename VARCHAR); INSERT INTO sk_4a VALUES (1, 'A', 'A'), (2, 'A', 'A'); "
        "CREATE TABLE sk_4b (unique_id INT, fn VARCHAR, forename VARCHAR); INSERT INTO sk_4b VALUES (3, 'A', 'A'); "
        "CREATE TABLE sk_4c (unique_id INT, fn VARCHAR, forename VARCHAR); INSERT INTO sk_4c VALUES (4, 'A', 'A'); "
        "CREATE TABLE sk_4d (unique_id INT, forename VARCHAR); INSERT INTO sk_4d VALUES (5, 'NULL'), (6, 'NULL'), (7, 'NULL'); "
        "CREATE TABLE sk_11 (unique_id INT, k VARCHAR); INSERT INTO sk_11 SELECT i, 'K_' || i::VARCHAR FROM range(1, 12) t(i); "
        "CREATE TABLE sk_dup_or (unique_id INT, city VARCHAR, state VARCHAR); "
        "INSERT INTO sk_dup_or VALUES (1, 'NY', 'CA'), (2, 'LA', 'CA'), (3, 'SF', 'CA'); "
        "CREATE TABLE sk_2k (unique_id INT, a VARCHAR, b VARCHAR, c VARCHAR); "
        "INSERT INTO sk_2k VALUES (1, 'v1', 'v1', 'v1'), (2, 'v1', 'v1', 'v1');"
    )

    assert [(r.block_key, r.block_size) for r in detect_block_skew(con, "sk_1col", "l.city = r.city")] == [("NY", 2)]
    assert [(r.block_key, r.block_size) for r in detect_block_skew(con, "s2", "l.k = r.k")] == [("K1", 2)]
    assert [
        (r.block_key, r.block_size)
        for r in detect_block_skew(con, ["sk_asym1", "sk_asym2"], "l.fn = r.forename", limit=5, link_type="link_only")
    ] == [("A", 4)]
    assert [(r.block_key, r.block_size) for r in detect_block_skew(con, "sk_1asym", "l.fn = r.forename")] == [("A", 2)]
    assert detect_block_skew(con, ["sk_ld1", "sk_ld2"], "l.fn = r.forename", link_type="link_and_dedupe") == []
    assert [
        (r.block_key, r.block_size)
        for r in detect_block_skew(
            con,
            ["sk_or_l", "sk_or_r"],
            "(l.city = r.city OR l.missing = r.missing) AND l.state = r.state",
            link_type="link_only",
        )
    ] == [("CA", 3)]
    assert [
        (r.block_key, r.block_size)
        for r in detect_block_skew(con, ["sk_4a", "sk_4b", "sk_4c", "sk_4d"], "l.fn = r.forename")
    ] == [("A", 4)]
    assert len(detect_block_skew(con, "sk_11", "l.k = r.k")) == 10
    assert detect_block_skew(con, "sk_11", "l.k = r.k", limit=-1) == []
    assert [
        (r.block_key, r.block_size)
        for r in detect_block_skew(con, ["sk_4a", "sk_4b", "sk_4c"], "l.fn = r.forename", link_type="link_only")
    ] == [("A", 4)]
    assert (
        detect_block_skew(con, "sk_dup_or", "l.city = r.city OR city_l = city_r OR l.state = r.state", limit=1)[
            0
        ].block_key
        == "CA"
    )
    assert detect_block_skew(con, "sk_2k", "l.a = r.c AND l.b = r.c")[0].block_key == "v1 - v1"
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '\\_fuse\\_skw\\_%' ESCAPE '\\'"
        ).fetchall()
        == []
    )


def test_counts_internal_defensive_branches(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Kill unreachable defensive fallbacks and internal signature mutants in blocking/counts.py."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ci_src (source_dataset VARCHAR, custom_pk INT, fn VARCHAR); "
        "INSERT INTO ci_src VALUES ('x', 1, 'Ada'); "
        "CREATE TABLE ci_two (a INT, fn VARCHAR); INSERT INTO ci_two VALUES (1, 'Ada');"
    )

    fb_strata = counts_mod._build_count_strata([], [10, 10], [0, 0], "link_only", 0.3)
    assert len(fb_strata) == 1
    assert fb_strata[0][2] == pytest.approx(1.0 / (0.3**2))
    assert counts_mod._build_count_strata(["s1"], [1], [1], "dedupe_only", 0.5) == [(["s1"], "dedupe_only", 1.0)]
    assert counts_mod._build_count_strata(["s1", "s2"], [10, 10], [10, 10], "link_only", 1.5) == [
        (["s1", "s2"], "link_only", 1.0)
    ]
    assert counts_mod._prepare_sampled_count_tables(con, ["ci_src"], 1.5, 42, "link_only", None)[3] == []
    assert counts_mod._collect_multi_strata(["a", "b"], [10, 10], [0, 5], "link_only") == []

    api = DuckDBAPI(connection=con)
    sdfs_single, uid_single = counts_mod._register_shared_count_sdfs(
        con, api, ["ci_src"], {"cfg": {"unique_id_column_name": "custom_pk"}}
    )
    assert uid_single == "custom_pk"
    assert any("source_dataset" in str(c) for c in sdfs_single[0].columns)
    sdfs_synth, uid_synth = counts_mod._register_shared_count_sdfs(con, api, ["ci_two"], {})
    assert uid_synth == "__fuse_uid"
    assert "__fuse_uid" in str(sdfs_synth[0].columns[0])

    or_sql = counts_mod._tree_skew_where(
        sqlglot.parse_one("l.city = r.city OR l.missing = r.missing", read="duckdb"), set(), None, None, {"city"}
    )
    assert or_sql.startswith('("city"')
    assert not or_sql.startswith("((")

    import splink.blocking_analysis as ba

    con.execute(
        "CREATE TABLE ci_u1 (source_dataset VARCHAR, __fuse_uid BIGINT, fn VARCHAR); INSERT INTO ci_u1 VALUES ('a', 1, 'Ada'); "
        "CREATE TABLE ci_u2 (source_dataset VARCHAR, fn VARCHAR); INSERT INTO ci_u2 VALUES ('b', 'Ada'); "
        "CREATE TABLE ci_2k AS SELECT i AS unique_id, 'S' AS k, 'Z' AS k2 FROM range(1, 2001) t(i); "
        "CREATE TABLE ci_1s (unique_id INT, k VARCHAR, k2 VARCHAR); INSERT INTO ci_1s VALUES (1, 'S', 'Z');"
    )
    sdfs_skip, _ = counts_mod._register_shared_count_sdfs(con, api, ["ci_u1", "ci_u2"], {})
    assert not any("source_dataset" in str(c) or "__fuse_uid_1" in str(c) for c in sdfs_skip[0].columns)

    with patch.object(
        ba, "count_comparisons_from_blocking_rules", wraps=ba.count_comparisons_from_blocking_rules
    ) as spy_ba:
        count_comparisons(con, "ci_2k", ["l.k = r.k", "l.k2 = r.k2"], record_sample_proportion=0.5, seed=42)
        assert not isinstance(spy_ba.call_args_list[0].args[0], list)
        spy_ba.reset_mock()
        count_comparisons(
            con,
            ["ci_1s", "ci_2k"],
            ["l.k = r.k", "l.k2 = r.k2"],
            link_type="link_and_dedupe",
            record_sample_proportion=0.5,
            seed=42,
        )
        assert any(not isinstance(c.args[0], list) for c in spy_ba.call_args_list)

    from fused_engine.splink_layer.training import compute_splink_n_largest_blocks

    with patch(
        "fused_engine.blocking.counts.compute_splink_n_largest_blocks", wraps=compute_splink_n_largest_blocks
    ) as spy_skw:
        detect_block_skew(con, ["ci_1s"], "l.k = r.k")
        assert isinstance(spy_skw.call_args.args[1], str)
