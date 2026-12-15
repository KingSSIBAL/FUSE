"""Unit tests for Review router endpoints, ticket store, and queue guards (/api/v1/review/*)."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from fused_engine.api.deps import fetch_records_by_uids, require_ident, set_active_store
from fused_engine.api.routers.review import (
    create_review_round,
    get_tool_page,
    issue_tool_ticket,
    split_pair_id,
    ticket_store,
)
from fused_engine.errors import FuseProblemError
from fused_engine.schemas import ReviewRoundCreateRequest
from fused_engine.splink_layer.slt_scoring import score_pairs_wide
from fused_engine.sqlutil import normalize_link_mode
from fused_engine.storage.models import BridgeResolution, Job, Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore, find_scored_parquets

if TYPE_CHECKING:
    from httpx import AsyncClient


def test_fetch_records_by_uids_retains_row_internal_unique_id(temp_project_store: ProjectStore) -> None:
    """Verify fetch_records_by_uids retains u_col when skip_internal_cols=True and u_col is '__row'."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE TABLE test_row_uid AS SELECT 42 AS __row, 'secret' AS __meta, 'test' AS name")
    by_key, by_uid, fallback_ucol = fetch_records_by_uids(
        con, input_tables={"test_row_uid": "test_row_uid"}, uids=["42"], skip_internal_cols=True
    )
    assert "42" in by_uid
    assert fallback_ucol == "__row"
    assert ("test_row_uid", "42") in by_key
    record = by_uid["42"]
    assert record["__row"] == 42
    assert record["name"] == "test"
    assert "__meta" not in record


def test_fetch_records_by_uids_sequence_and_fallback_ucol(temp_project_store: ProjectStore) -> None:
    """Verify fetch_records_by_uids accepts Sequence[Any] and updates fallback column from subsequent valid table (ENG-API-UID-TYPE-FALLBACK)."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE TABLE test_custom_uid AS SELECT 999 AS custom_id, 'Alice' AS name")
    by_key, by_uid, fallback_ucol = fetch_records_by_uids(
        con, input_tables={"missing_tbl": "missing_tbl", "test_custom_uid": "test_custom_uid"}, uids=(999,)
    )
    assert fallback_ucol == "custom_id"
    assert "999" in by_uid
    assert ("test_custom_uid", "999") in by_key
    assert by_uid["999"]["name"] == "Alice"


def test_fetch_records_by_uids_uses_configured_unique_id_col(temp_project_store: ProjectStore) -> None:
    """Verify fetch_records_by_uids resolves mapped/case-variant cfg['sources'][*]['unique_id_col'] and require_ident bounds."""
    assert require_ident("a" * 128, "col") == "a" * 128
    for bad_id in ("foo\n", "a" * 129):
        with pytest.raises(FuseProblemError) as ei:
            require_ident(bad_id, "col")
        assert ei.value.status_code == 400
        assert ei.value.code == "INVALID_IDENTIFIER"

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE TABLE src_custom AS SELECT 1 AS __row, 'rec_42' AS person_id, 'Alice' AS name")
    con.execute("CREATE OR REPLACE TABLE src_top AS SELECT 1 AS __row, 'top_7' AS top_uid, 'Bob' AS name")
    con.execute(
        "CREATE OR REPLACE TABLE src_right AS SELECT 1 AS __row, 'decoy' AS top_uid, 'R-9' AS right_id, 'Carol' AS name"
    )
    cfg = temp_project_store.read_config()
    cfg["sources"] = [
        {
            "name": "custom",
            "unique_id_col": "raw_id",
            "columns": ["raw_id", "name"],
            "mapping": {"raw_id": "person_id"},
        },
        {"name": "top", "columns": ["top_uid", "name"]},
        {
            "name": "RIGHT",
            "unique_id_col": "raw_rid",
            "columns": ["raw_rid", "top_uid", "name"],
            "mapping": {"raw_rid": "right_id"},
        },
    ]
    cfg["unique_id_column_name"] = "top_uid"
    temp_project_store.write_config(cfg)
    set_active_store(temp_project_store)
    try:
        by_key, by_uid, ucol = fetch_records_by_uids(con, input_tables={"custom": "src_custom"}, uids=["rec_42"])
        assert ucol == "person_id"
        assert ("custom", "rec_42") in by_key
        assert by_uid["rec_42"]["name"] == "Alice"

        _, top_by_uid, top_ucol = fetch_records_by_uids(con, input_tables={"top": "src_top"}, uids=["top_7"])
        assert top_ucol == "top_uid"
        assert top_by_uid["top_7"]["name"] == "Bob"

        _, r_by_uid, r_ucol = fetch_records_by_uids(con, input_tables={"right": "src_right"}, uids=["R-9"])
        assert r_ucol == "right_id"
        assert r_by_uid["R-9"]["name"] == "Carol"
    finally:
        set_active_store(None)


def test_fetch_records_by_uids_with_uid_column_and_empty_active_scored_dir(temp_project_store: ProjectStore) -> None:
    """Verify fetch_records_by_uids handles a table with a 'uid' column and find_scored_parquets does not fall back from an empty active scored dir."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_with_uid (unique_id VARCHAR, uid VARCHAR, name VARCHAR); INSERT INTO src_with_uid VALUES ('u1', 'other_uid', 'Alice')"
    )
    by_key, by_uid, fallback_ucol = fetch_records_by_uids(con, input_tables={"with_uid": "src_with_uid"}, uids=["u1"])
    assert fallback_ucol == "unique_id"
    assert by_key[("with_uid", "u1")]["uid"] == "other_uid"
    assert by_uid["u1"]["name"] == "Alice"

    other_dir = temp_project_store.project_dir / "pairs" / "hash_other" / "scored" / "v0001"
    other_dir.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 3.0 AS match_weight) TO '{(other_dir / 'part-0.parquet').as_posix()}' (FORMAT PARQUET)"
    )
    active_scored = temp_project_store.project_dir / "pairs" / "hash_active" / "scored"
    active_scored.mkdir(parents=True, exist_ok=True)

    cfg = temp_project_store.read_config()
    temp_project_store.write_config({**cfg, "active_blocking_hash": "hash_active"})
    assert find_scored_parquets(temp_project_store) == []

    temp_project_store.write_config({**cfg, "active_blocking_hash": "hash_absent"})
    assert find_scored_parquets(temp_project_store) == []


def test_review_custom_uid_round_truth_candidates_and_slt(temp_project_store: ProjectStore) -> None:
    """Verify review router helpers and round creation resolve custom UID columns without falling back to cols[0]."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (first_name VARCHAR, \"PERSON_ID\" VARCHAR, cluster VARCHAR); INSERT INTO src_people VALUES ('Ada', 'p1', 'c1'), ('Ada', 'p2', 'c1')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (person_id_l VARCHAR, person_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('p1', 'p2', 2.5)"
    )
    pool_dir = temp_project_store.project_dir / "pairs" / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"person_id_l": ["p1"], "person_id_r": ["p2"], "match_weight": [2.5]}), pool_dir / "pool_v0001.parquet"
    )

    cfg = temp_project_store.read_config()
    cfg["sources"] = [
        {"name": "people", "unique_id_col": "person_id", "columns": ["first_name", "PERSON_ID", "cluster"]}
    ]
    temp_project_store.write_config(cfg)

    comp = {
        "output_column_name": "first_name",
        "comparison_levels": [
            {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"first_name_l" = "first_name_r"'},
            {"sql_condition": "ELSE"},
        ],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_rev", name="Rev", kind="human"))
        sess.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "comparisons": [comp]},
                threshold_weight=0.0,
                applied=True,
            )
        )
        sess.commit()

    with patch("fused_engine.api.routers.review.sample_review_batch_cte", return_value=[]):
        rr = create_review_round(
            ReviewRoundCreateRequest(label_set_id="ls_rev", sample_size=1), store=temp_project_store
        )
        assert rr.record_ids == ["p1:p2"]


def test_review_split_pair_id_and_collect_seen_uids_colon_uids(temp_project_store: ProjectStore) -> None:
    """Verify split_pair_id, dedup_and_format_batch, and _collect_seen_uids handle colon-containing UIDs across single/multi-source."""

    assert split_pair_id("src_a:urn:1:src_b:200", known_sources={"src_a", "src_b"}) == (
        "src_a",
        "urn:1",
        "src_b",
        "200",
    )
    assert split_pair_id("default:urn:1:default:200") == ("default", "urn:1", "default", "200")
    assert split_pair_id("default:urn:1:default:urn:2") == ("default", "urn:1", "default", "urn:2")
    assert split_pair_id("urn:1:urn:2", single_source=True) == (None, "urn:1", None, "urn:2")
    assert split_pair_id("urn:1:urn:2", known_sources={"urn"}, known_uids={"urn:1", "urn:2"}) == (
        None,
        "urn:1",
        None,
        "urn:2",
    )
    assert split_pair_id("a:1:b:2", known_sources={"a", "b"}, known_uids={"a:1:b:2"}) is None
    assert split_pair_id("a:1:a:2:a:3", known_sources={"a"}, known_uids={"1:a:2", "3"}) == ("a", "1:a:2", "a", "3")
    assert split_pair_id("urn:1:200", known_uids={"urn:1", "200"}) == (None, "urn:1", None, "200")
    assert split_pair_id("urn:1:200") == (None, "urn:1", None, "200")
    assert split_pair_id("urn:1", known_uids={"urn:1"}) is None


@pytest.mark.asyncio
async def test_review_colon_uid_round_create_auto_label_and_tool_page(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify colon-UID round creation, seen-UID exclusion, auto_label_round, and get_tool_page end-to-end."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ent (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_ent VALUES ('urn:1', 'AliceColon1', 'c1'), ('urn:2', 'AliceColon2', 'c1'), ('200', 'Alice200', 'c1'), ('urn:3', 'BobColon3', 'c2'), ('201', 'Bob201', 'c2'); "
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('urn:1', '200', 0.2, 0.55), ('urn:3', '201', 0.3, 0.57);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "ent", "unique_id_col": "unique_id", "truth_col": "cluster"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_colon", name="ColonSet", kind="simulation"))
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h_colon",
                applied=True,
                threshold_weight=0.0,
                settings_json={"link_type": "dedupe_only"},
            )
        )
        s.add(
            ReviewRound(
                id="rr_ss_unpref",
                label_set_id="ls_colon",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["urn:1:urn:2", "urn:1:200"],
            )
        )
        s.commit()

    # Auto-label handles unprefixed single-source colon UIDs ('urn:1:urn:2', 'urn:1:200')
    r_auto_ss = await client.post("/api/v1/review/rounds/rr_ss_unpref/auto-label")
    assert r_auto_ss.status_code == 200
    assert r_auto_ss.json()["status"] == "ready_to_retrain"
    with temp_project_store.get_sqlite_session() as s:
        lbls = list(s.query(Label).filter(Label.round_id == "rr_ss_unpref").all())
        assert {(lbl.uid_l, lbl.uid_r, lbl.clerical_match_score) for lbl in lbls} == {
            ("urn:1", "urn:2", 1.0),
            ("200", "urn:1", 1.0),
        }

    # Next review round excludes seen colon UIDs even when scored_pairs carries source_dataset_l/r='src_ent'
    con.execute(
        "DROP TABLE scored_pairs; "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_ent', 'urn:1', 'src_ent', '200', 0.2, 0.55), ('src_ent', 'urn:3', 'src_ent', '201', 0.3, 0.57);"
    )
    r_round = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_colon", "sample_size": 1})
    assert r_round.status_code == 200
    assert r_round.json()["record_ids"] in (["src_ent:urn:3:src_ent:201"], ["src_ent:201:src_ent:urn:3"])

    # Tool page resolves both 'urn:1:200' and 'urn:1:urn:2' in single-source mode
    for rec_id, expected_txt in (("urn:1:200", "Alice200"), ("urn:1:urn:2", "AliceColon2")):
        tk = (await client.get("/api/v1/review/tool-ticket", params={"record_id": rec_id})).json()["ticket_id"]
        pg = await client.get(f"/api/v1/review/tool/{tk}")
        assert pg.status_code == 200
        assert pg.headers.get("cache-control") == "no-store"
        assert "AliceColon1" in pg.text
        assert expected_txt in pg.text

    # Multisource colon UIDs: next-round exclusion, multi-colon anchor UID, synthetic truth-key collision, and get_tool_page
    con.execute(
        "DROP TABLE src_ent; DROP TABLE scored_pairs; "
        "CREATE TABLE src_a (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_a VALUES ('urn:1', 'MultiAda', 'c_ms'), ('1', 'OneA', 'c_col'), ('2', 'TwoA', 'c_col'), ('1:a:2', 'TrapA', 'c_trap'), ('a:1:b:2', 'AnchorMulti', 'c_anc'); "
        "CREATE TABLE src_b (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_b VALUES ('200', 'MultiAdaB', 'c_ms'), ('urn:3', 'MultiNext', 'c_next'), ('201', 'MultiNextB', 'c_next'), ('900', 'AnchorPartner', 'c_anc'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_a', 'urn:1', 'src_b', '200', 4.0, 0.94), ('src_a', 'a:1:b:2', 'src_b', '900', 3.5, 0.91), ('src_a', 'urn:3', 'src_b', '201', 0.2, 0.55);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "a", "truth_col": "cluster"}, {"name": "b", "truth_col": "cluster"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_ms", name="MultiColonSet", kind="simulation"))
        s.add(
            ReviewRound(
                id="rr_ms_colon",
                label_set_id="ls_ms",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["src_a:urn:1:src_b:200", "a:1:a:2", "a:1:b:2"],
            )
        )
        s.commit()

    r_auto_ms = await client.post("/api/v1/review/rounds/rr_ms_colon/auto-label")
    assert r_auto_ms.status_code == 200
    assert r_auto_ms.json()["status"] == "ready_to_retrain"
    with temp_project_store.get_sqlite_session() as s:
        ms_lbls = {
            (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r, lbl.clerical_match_score)
            for lbl in s.query(Label).filter(Label.round_id == "rr_ms_colon").all()
        }
        assert ("src_a", "urn:1", "src_b", "200", 1.0) in ms_lbls
        assert ("a", "1", "a", "2", 1.0) in ms_lbls
        assert any({lbl[1], lbl[3]} == {"a:1:b:2", "900"} and lbl[4] == 1.0 for lbl in ms_lbls)

    r_round_ms = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_ms", "sample_size": 1})
    assert r_round_ms.status_code == 200
    assert r_round_ms.json()["record_ids"] in (["src_a:urn:3:src_b:201"], ["src_b:201:src_a:urn:3"])

    tk_ms = (await client.get("/api/v1/review/tool-ticket", params={"record_id": "src_a:urn:1:src_b:200"})).json()[
        "ticket_id"
    ]
    pg_ms = await client.get(f"/api/v1/review/tool/{tk_ms}")
    assert pg_ms.status_code == 200
    assert "MultiAda" in pg_ms.text
    assert "MultiAdaB" in pg_ms.text


@pytest.mark.asyncio
async def test_review_split_pair_id_single_source_prefix_and_auto_label_source_lookup(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify single source-prefixed UIDs are not mis-split and auto_label/seen/tool_page preserve per-source identity."""

    assert split_pair_id("src_a:10", known_sources={"src_a", "src_b"}, known_uids={"10"}) is None
    assert split_pair_id("src_a:10", known_sources={"a", "b"}) is None
    assert split_pair_id("src_a:urn:1", known_sources={"a", "b"}, known_uids={"urn:1"}) is None
    assert split_pair_id("src_a:10", known_sources={"src_a"}, known_uids={"src_a", "10"}) == (None, "src_a", None, "10")
    assert split_pair_id("src_a:10", known_sources={"src_a"}, known_pairs={("default", "src_a", "default", "10")}) == (
        None,
        "src_a",
        None,
        "10",
    )

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_a VALUES ('10', 'AdaA', 'c_match'), ('99', 'OtherA', 'c_other_a'); "
        "CREATE TABLE src_b (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_b VALUES ('10', 'WrongB', 'c_wrong_b'), ('20', 'AdaB', 'c_match'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_a', '10', 'src_b', '20', 4.0, 0.94), ('src_b', '10', 'src_a', '99', 5.0, 0.98);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "a", "truth_col": "cluster"}, {"name": "b", "truth_col": "cluster"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_overlap", name="OverlapSet", kind="simulation"))
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h_ov",
                applied=True,
                threshold_weight=0.0,
                settings_json={"link_type": "link_only"},
            )
        )
        s.add(
            ReviewRound(
                id="rr_pref_anc",
                label_set_id="ls_overlap",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["src_a:10"],
            )
        )
        s.add(
            ReviewRound(
                id="rr_raw_anc",
                label_set_id="ls_overlap",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["20"],
            )
        )
        s.commit()

    for rr_id in ("rr_pref_anc", "rr_raw_anc"):
        resp = await client.post(f"/api/v1/review/rounds/{rr_id}/auto-label")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ready_to_retrain"
        with temp_project_store.get_sqlite_session() as s:
            lbls = {
                (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r, lbl.clerical_match_score)
                for lbl in s.query(Label).filter(Label.round_id == rr_id).all()
            }
            assert lbls == {("src_a", "10", "src_b", "20", 1.0)}

    tk_anc = (await client.get("/api/v1/review/tool-ticket", params={"record_id": "src_a:10"})).json()["ticket_id"]
    pg_anc = await client.get(f"/api/v1/review/tool/{tk_anc}")
    assert pg_anc.status_code == 200
    assert "AdaA" in pg_anc.text
    assert "AdaB" in pg_anc.text
    assert "WrongB" not in pg_anc.text


def test_review_multisource_overlapping_uid_round_and_tool_limit_order(temp_project_store: ProjectStore) -> None:
    """Verify multi-source create_review_round preserves overlapping bare UIDs and tool comparisons filter/order before LIMIT 100."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, first_name VARCHAR); INSERT INTO src_a VALUES ('10', 'AdaA'), ('30', 'CarlA'), ('99', 'OtherA'); "
        "CREATE TABLE src_b (unique_id VARCHAR, first_name VARCHAR); INSERT INTO src_b VALUES ('10', 'BobB'), ('20', 'AdaB'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_a', '10', 'src_b', '20', 0.2, 0.55), ('src_b', '10', 'src_a', '30', 0.3, 0.57);"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_ov_bare", name="OverlapBare", kind="human"))
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h_ov_bare",
                applied=True,
                threshold_weight=0.0,
                settings_json={"link_type": "link_only"},
            )
        )
        # Round 1 saw src_a:10 and src_b:20; Label also marks src_a:30 seen, leaving only src_b:10 unseen.
        s.add(
            ReviewRound(
                id="rr_ov_1",
                label_set_id="ls_ov_bare",
                model_in_version="v0001",
                status="completed",
                record_ids_json=["src_a:10:src_b:20"],
            )
        )
        s.flush()
        s.add(
            Label(
                id="lbl_ov_1",
                label_set_id="ls_ov_bare",
                round_id="rr_ov_1",
                src_l="src_a",
                uid_l="30",
                src_r="src_b",
                uid_r="20",
                clerical_match_score=0.0,
                reviewer="human",
                queue_source="manual",
            )
        )
        s.commit()

    rr2 = create_review_round(
        ReviewRoundCreateRequest(label_set_id="ls_ov_bare", sample_size=1), store=temp_project_store
    )
    assert rr2.record_ids in (["src_b:10:src_a:30"], ["src_a:30:src_b:10"])


def test_review_parquet_fallback_exhausted_pool_raises_422(temp_project_store: ProjectStore) -> None:
    """Verify create_review_round does not fall back to read_parquet without seen-UID filtering once pool pairs are seen."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ent (unique_id VARCHAR, name VARCHAR); INSERT INTO src_ent VALUES ('1', 'Ada'), ('2', 'Ada')"
    )
    pool_dir = temp_project_store.project_dir / "pairs" / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [0.5]}), pool_dir / "pool_v0001.parquet"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "ent"}]}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_exh", name="Exhausted", kind="human"))
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "dedupe_only"},
                threshold_weight=0.0,
                applied=True,
            )
        )
        s.add(
            ReviewRound(
                id="rr_exh_1",
                label_set_id="ls_exh",
                model_in_version="v0001",
                status="completed",
                record_ids_json=["1:2"],
            )
        )
        s.commit()

    with pytest.raises(HTTPException) as exc_info:
        create_review_round(ReviewRoundCreateRequest(label_set_id="ls_exh", sample_size=1), store=temp_project_store)
    assert exc_info.value.status_code == 422


def test_scored_candidates_with_sources_default_blank_null(temp_project_store: ProjectStore) -> None:
    """Verify candidate lookup matches NULL, blank, and 'default' sources while excluding other sources."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_b', '10', 'src_a', '99', 9.0), (NULL, '10', 'src_b', '20', 4.0), ('', '10', 'src_b', '21', 3.0), ('default', '10', 'src_b', '22', 2.0)"
    )
    con.execute("CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('10')")
    con.execute("CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('20'), ('21'), ('22'), ('99')")
    cfg = {**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}
    temp_project_store.write_config(cfg)
    set_active_store(temp_project_store)
    tk = issue_tool_ticket(record_id="src_a:10")
    page = get_tool_page(tk.ticket_id, store=temp_project_store)
    assert page.status_code == 200


def test_review_multisource_colon_prefix_collision_not_excluded(temp_project_store: ProjectStore) -> None:
    """Verify seen 'src_b:10' in src_a does not emit bare 'src_b:10' or falsely exclude unseen ('src_b', '10')."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('src_b:10', 'TrapA'), ('30', 'PartnerA'); "
        "CREATE TABLE src_b (unique_id VARCHAR, name VARCHAR); INSERT INTO src_b VALUES ('10', 'TargetB'), ('20', 'PartnerB'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_a', 'src_b:10', 'src_b', '20', 0.2, 0.55), ('src_b', '10', 'src_a', '30', 0.3, 0.57)"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_col_ms", name="ColonPrefixMS", kind="human"))
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "link_only"},
                threshold_weight=0.0,
                applied=True,
            )
        )
        s.add(
            ReviewRound(
                id="rr_col_1",
                label_set_id="ls_col_ms",
                model_in_version="v0001",
                status="completed",
                record_ids_json=["src_a:src_b:10:src_b:20"],
            )
        )
        s.commit()

    rr2 = create_review_round(
        ReviewRoundCreateRequest(label_set_id="ls_col_ms", sample_size=1), store=temp_project_store
    )
    assert rr2.record_ids in (["src_b:10:src_a:30"], ["src_a:30:src_b:10"])


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        ({"link_mode": "dedupe"}, True),
        ({"link_mode": " dedupe_only "}, True),
        ({"link_mode": "LINK_ONLY", "sources": [{"name": "a"}]}, True),
        ({"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}, False),
        ({"link_mode": None, "sources": [{"name": "a"}]}, True),
        ({"link_mode": None, "sources": [{"name": "a"}, {"name": "b"}]}, True),
    ],
)
def test_review_is_single_source_cfg_normalizes_link_mode(cfg: dict[str, Any], expected: bool) -> None:
    """Verify single source resolution normalizes whitespace/casing/None link_mode values."""
    sources = cfg.get("sources") or []
    is_ss = len(sources) <= 1 or normalize_link_mode(cfg.get("link_mode")) in ("dedupe", "dedupe_only")
    assert is_ss is expected


def test_review_settings_strip_fuse_keys_and_hydrate_nonpk_uid_collision(temp_project_store: ProjectStore) -> None:
    """Verify _load_active_review_settings strips __fuse_* keys and _hydrate_and_score_wide prevents non-PK UID collisions."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_left (left_pk VARCHAR, first_name VARCHAR); INSERT INTO src_left VALUES ('l1', 'Ada')"
    )
    con.execute(
        "CREATE TABLE src_right (right_pk VARCHAR, left_pk INTEGER, first_name VARCHAR); INSERT INTO src_right VALUES ('r10', 1, 'Grace'), ('r20', 1, 'Grace')"
    )
    cfg: dict[str, Any] = {
        "link_mode": "link_and_dedupe",
        "unique_id_column_name": "left_pk",
        "sources": [{"name": "left", "unique_id_col": "left_pk"}, {"name": "right", "unique_id_col": "right_pk"}],
    }
    temp_project_store.write_config(cfg)
    comp = {
        "output_column_name": "first_name",
        "comparison_levels": [
            {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"first_name_l" = "first_name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={
                    "link_type": "link_and_dedupe",
                    "unique_id_column_name": "left_pk",
                    "comparisons": [comp],
                    "__fuse_splink_version": "5.0.0",
                    "__fuse_extra": True,
                },
                applied=True,
            )
        )
        s.commit()

    with patch("fused_engine.api.routers.review.score_pairs_wide", wraps=score_pairs_wide) as spy_spw:
        ticket, _ = ticket_store.issue_ticket_with_nonce(
            "right:r10:right:r20", model_version="v0001", scores_visible=True
        )
        html = bytes(get_tool_page(ticket, store=temp_project_store).body).decode("utf-8")
        assert "Grace" in html
        assert "match_weight" in html
        assert spy_spw.call_args.kwargs["cfg"]["sources"][1]["unique_id_col"] == "right_pk"


def test_review_settings_single_source_fallback_and_link_dedupe_scoring(temp_project_store: ProjectStore) -> None:
    """Verify _load_active_review_settings clamps 1-source link_only to dedupe_only and normalizes 2-source link_dedupe for wide scoring."""

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id VARCHAR, age INTEGER); INSERT INTO src_a VALUES ('1', 30)")
    con.execute("CREATE TABLE src_b (unique_id VARCHAR, age DOUBLE); INSERT INTO src_b VALUES ('2', 30.5)")
    cfg_2s: dict[str, Any] = {
        "link_mode": "link_and_dedupe",
        "sources": [{"name": "a", "unique_id_col": "unique_id"}, {"name": "b", "unique_id_col": "unique_id"}],
    }
    temp_project_store.write_config(cfg_2s)
    age_comp = {
        "output_column_name": "age",
        "comparison_levels": [
            {"sql_condition": '"age_l" IS NULL OR "age_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"age_l" = "age_r"', "m_probability": 0.9, "u_probability": 0.05},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.95},
        ],
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={
                    "link_type": "link_dedupe",
                    "unique_id_column_name": "unique_id",
                    "probability_two_random_records_match": 0.05,
                    "comparisons": [age_comp],
                },
                applied=True,
            )
        )
        s.commit()

    ticket, _ = ticket_store.issue_ticket_with_nonce("a:1:b:2", model_version="v0001", scores_visible=True)
    html = bytes(get_tool_page(ticket, store=temp_project_store).body).decode("utf-8")
    assert "30.5" in html


def test_review_case_insensitive_source_hydration_split_and_tool_lookup(temp_project_store: ProjectStore) -> None:
    """Verify split_pair_id, _resolve_source_pk_map, _hydrate, and _load_candidate_comparisons match source keys case-insensitively."""

    assert split_pair_id("SRC_A:10:SRC_B:20", known_sources={"a", "b", "src_a", "src_b"}, known_uids={"10", "20"}) == (
        "SRC_A",
        "10",
        "SRC_B",
        "20",
    )
    assert split_pair_id("src_a:İSTANBUL:SRC_B:20", known_sources={"src_a", "src_b"}) == (
        "src_a",
        "İSTANBUL",
        "SRC_B",
        "20",
    )
    assert split_pair_id("SRC_A:10", known_sources={"a", "b"}, known_uids={"10"}) is None

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_left (left_pk VARCHAR, first_name VARCHAR); INSERT INTO src_left VALUES ('10', 'Ada')"
    )
    con.execute(
        "CREATE TABLE src_right (right_pk VARCHAR, first_name VARCHAR); INSERT INTO src_right VALUES ('10', 'Grace')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_left', '10', 'src_right', '10', 4.0, 0.94)"
    )
    cfg: dict[str, Any] = {
        "link_mode": "link_only",
        "sources": [{"name": "left", "unique_id_col": "left_pk"}, {"name": "right", "unique_id_col": "right_pk"}],
    }
    temp_project_store.write_config(cfg)

    ticket, _ = ticket_store.issue_ticket_with_nonce("SRC_LEFT:10:SRC_RIGHT:10", model_version=None)
    html = bytes(get_tool_page(ticket, store=temp_project_store).body).decode("utf-8")
    assert "Ada" in html
    assert "Grace" in html


@pytest.mark.asyncio
async def test_create_review_round_chains_unapplied_model_out_and_samples_incremental_edges(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify Next Review Batch chains unapplied model_out_version (ignoring aborted rounds), samples incremental_edges.parquet, and lowers candidate min_weight."""
    from datetime import UTC, datetime, timedelta

    import pyarrow as pa
    import pyarrow.parquet as pq

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ent (unique_id VARCHAR, name VARCHAR); INSERT INTO src_ent VALUES ('1','A'),('2','A'),('3','B'),('4','B'),('5','B'),('6','C'),('7','C')"
    )
    bhash = "h_chain_00000001"
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "active_blocking_hash": bhash,
            "sources": [{"name": "ent"}],
        }
    )

    pool_dir = temp_project_store.pairs_dir / bhash / "pool"
    scored_v2_dir = temp_project_store.pairs_dir / bhash / "scored" / "v0002"
    pool_dir.mkdir(parents=True, exist_ok=True)
    scored_v2_dir.mkdir(parents=True, exist_ok=True)

    pq.write_table(
        pa.table(
            {
                "unique_id_l": ["1"],
                "unique_id_r": ["2"],
                "match_weight": [0.1],
                "pair_id": pa.array([101], type=pa.uint64()),
            }
        ),
        pool_dir / "review_pool_v0001.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "unique_id_l": ["3"],
                "unique_id_r": ["4"],
                "match_weight": [-1.9],
                "pair_id": pa.array([202], type=pa.uint64()),
            }
        ),
        pool_dir / "review_pool_v0002.parquet",
    )
    pq.write_table(
        pa.table({"unique_id_l": ["3", "3", "4"], "unique_id_r": ["4", "5", "5"], "match_weight": [-1.9, -6.5, -6.5]}),
        scored_v2_dir / "scored_0.parquet",
    )
    pq.write_table(
        pa.table({"unique_id_l": ["6"], "unique_id_r": ["7"], "match_weight": [-1.95]}),
        scored_v2_dir / "incremental_edges.parquet",
    )

    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_chain", name="ChainSet", kind="human"))
        s.add(
            ModelVersion(
                version="v0001", kind="em", blocking_hash=bhash, applied=True, threshold_weight=0.0, created_at=t0
            )
        )
        s.add(
            ModelVersion(
                version="v0002",
                kind="labels",
                parent_version="v0001",
                blocking_hash=bhash,
                applied=False,
                threshold_weight=-2.0,
                created_at=t0 + timedelta(seconds=1),
            )
        )
        s.add(
            ModelVersion(
                version="v0003",
                kind="labels",
                parent_version="v0002",
                blocking_hash=bhash,
                applied=False,
                threshold_weight=-2.0,
                created_at=t0 + timedelta(seconds=2),
            )
        )
        s.flush()
        s.add(
            ReviewRound(
                id="rr_c1",
                label_set_id="ls_chain",
                model_in_version="v0001",
                model_out_version="v0002",
                status="completed",
                record_ids_json=["1:2"],
                started_at=t0,
                finished_at=t0 + timedelta(seconds=1),
            )
        )
        s.add(
            ReviewRound(
                id="rr_c2_aborted",
                label_set_id="ls_chain",
                model_in_version="v0002",
                model_out_version="v0003",
                status="aborted",
                record_ids_json=[],
                started_at=t0 + timedelta(seconds=2),
                finished_at=t0 + timedelta(seconds=3),
            )
        )
        s.commit()

    r_next = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_chain", "sample_size": 2})
    assert r_next.status_code == 200
    body = r_next.json()
    assert body["model_in_version"] == "v0002"
    rec_ids = set(body["record_ids"])
    assert len(rec_ids) == 2
    assert bool(rec_ids & {"3:4", "4:3"})
    assert bool(rec_ids & {"6:7", "7:6"})

    cand_pq = temp_project_store.project_dir / "review" / f"round_{body['id']}_candidates.parquet"
    cand_weights = [
        float(r[0]) for r in con.execute(f"SELECT match_weight FROM read_parquet('{cand_pq.as_posix()}')").fetchall()
    ]
    assert any(w == pytest.approx(-6.5) for w in cand_weights)


@pytest.mark.asyncio
async def test_split_pair_id_and_tool_page_strip_redundant_bridge_source_prefix_preserving_native(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify redundant <src>: prefixes on BridgeResolution/Focus Mode pairs strip cleanly while native <src>:* PKs stay intact."""
    assert split_pair_id(
        "Sales_B:::Sales_B:11:::Sales_A:::Sales_A:1", known_sources={"Sales_A", "Sales_B"}, known_uids={"11", "1"}
    ) == ("Sales_B", "11", "Sales_A", "1")
    assert split_pair_id(
        "Sales_B:::Sales_B:99:::Sales_A:::1", known_sources={"Sales_A", "Sales_B"}, known_uids={"Sales_B:99", "1"}
    ) == ("Sales_B", "Sales_B:99", "Sales_A", "1")

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_Sales_A (unique_id VARCHAR, full_name VARCHAR); INSERT INTO src_Sales_A VALUES ('1', 'AliceSmithA')"
    )
    con.execute(
        "CREATE TABLE src_Sales_B (unique_id VARCHAR, full_name VARCHAR); INSERT INTO src_Sales_B VALUES ('11', 'AliceDeltaB'), ('Sales_B:99', 'NativeColonB')"
    )
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); INSERT INTO clusters VALUES ('cl_a1', 'Sales_A:1', 'Sales_A')"
    )
    comp = {
        "output_column_name": "full_name",
        "comparison_levels": [
            {"sql_condition": '"full_name_l" IS NULL OR "full_name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"full_name_l" = "full_name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    temp_project_store.write_config(
        {"link_mode": "link_and_dedupe", "sources": [{"name": "Sales_A"}, {"name": "Sales_B"}]}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "link_and_dedupe", "comparisons": [comp]},
                applied=True,
            )
        )
        s.add(Job(id="j_br_pref", kind="incremental_match", status="done"))
        s.flush()
        s.add(
            BridgeResolution(
                id="br_pref_1",
                incremental_job_id="j_br_pref",
                uid="Sales_B:11",
                src="Sales_B",
                candidate_cluster_ids_json=["cl_a1"],
                status="pending",
            )
        )
        s.commit()

    tk_pair = (
        await client.get(
            "/api/v1/review/tool-ticket", params={"record_id": "Sales_B:::Sales_B:11:::Sales_A:::Sales_A:1"}
        )
    ).json()["ticket_id"]
    pg_pair = await client.get(f"/api/v1/review/tool/{tk_pair}")
    assert pg_pair.status_code == 200
    assert "AliceDeltaB" in pg_pair.text
    assert "AliceSmithA" in pg_pair.text

    tk_br = (
        await client.get("/api/v1/review/tool-ticket", params={"bridge_id": "br_pref_1", "queue_source": "bridge"})
    ).json()["ticket_id"]
    pg_br = await client.get(f"/api/v1/review/tool/{tk_br}")
    assert pg_br.status_code == 200
    assert "AliceDeltaB" in pg_br.text
    assert "AliceSmithA" in pg_br.text

    tk_nat = (
        await client.get("/api/v1/review/tool-ticket", params={"record_id": "Sales_B:::Sales_B:99:::Sales_A:::1"})
    ).json()["ticket_id"]
    pg_nat = await client.get(f"/api/v1/review/tool/{tk_nat}")
    assert pg_nat.status_code == 200
    assert "NativeColonB" in pg_nat.text
    assert "AliceSmithA" in pg_nat.text

    tk_nat_col = (await client.get("/api/v1/review/tool-ticket", params={"record_id": "Sales_B:99:Sales_A:1"})).json()[
        "ticket_id"
    ]
    pg_nat_col = await client.get(f"/api/v1/review/tool/{tk_nat_col}")
    assert pg_nat_col.status_code == 200
    assert "NativeColonB" in pg_nat_col.text
    assert "AliceSmithA" in pg_nat_col.text


@pytest.mark.asyncio
async def test_holdout_round_cursor_completion_guards(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify PUT /review/rounds/{id}/cursor enforces holdout completeness and at least one decided label."""
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_hum_g", name="HumG", kind="human"),
                LabelSet(id="ls_ho_g", name="HoG", kind="holdout"),
                ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True),
                ReviewRound(
                    id="rr_hum_empty",
                    label_set_id="ls_hum_g",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=["a:1:a:2"],
                ),
                ReviewRound(
                    id="rr_ho_empty",
                    label_set_id="ls_ho_g",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=[],
                ),
                ReviewRound(
                    id="rr_ho_two",
                    label_set_id="ls_ho_g",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=["a:1:a:2", "a:3:a:4"],
                ),
            ]
        )
        s.commit()

    # Non-holdout and zero-target holdout complete without labels; non-completed cursor updates succeed (including < "completed")
    assert (
        await client.put("/api/v1/review/rounds/rr_hum_empty/cursor", json={"current_index": 0, "status": "completed"})
    ).status_code == 200
    assert (
        await client.put("/api/v1/review/rounds/rr_ho_empty/cursor", json={"current_index": 0, "status": "completed"})
    ).status_code == 200
    assert (
        await client.put("/api/v1/review/rounds/rr_ho_two/cursor", json={"current_index": 1, "status": "in_progress"})
    ).status_code == 200
    assert (
        await client.put("/api/v1/review/rounds/rr_ho_two/cursor", json={"current_index": 1, "status": "aborted"})
    ).status_code == 200

    # 0 of 2 annotated -> 409 HOLDOUT_INCOMPLETE
    r0 = await client.put("/api/v1/review/rounds/rr_ho_two/cursor", json={"current_index": 1, "status": "completed"})
    assert (r0.status_code, r0.json()["code"]) == (409, "HOLDOUT_INCOMPLETE")
    assert "0 of 2 pairs annotated (0 decided)" in r0.json()["detail"]

    # 2 annotated but all Unsure (0 decided) -> 409 HOLDOUT_INCOMPLETE
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                Label(
                    id="lg_1",
                    label_set_id="ls_ho_g",
                    round_id="rr_ho_two",
                    uid_l="1",
                    src_l="a",
                    uid_r="2",
                    src_r="a",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    id="lg_2",
                    label_set_id="ls_ho_g",
                    round_id="rr_ho_two",
                    uid_l="3",
                    src_l="a",
                    uid_r="4",
                    src_r="a",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        s.commit()
    r_uns = await client.put("/api/v1/review/rounds/rr_ho_two/cursor", json={"current_index": 2, "status": "completed"})
    assert (r_uns.status_code, r_uns.json()["code"]) == (409, "HOLDOUT_INCOMPLETE")
    assert "2 of 2 pairs annotated (0 decided)" in r_uns.json()["detail"]

    # Updating one label to decided (1 decided, 2 annotated) satisfies annotated >= 2 and decided >= 1
    with temp_project_store.get_sqlite_session() as s:
        lbl = s.get(Label, "lg_1")
        assert lbl is not None
        lbl.clerical_match_score = 1.0
        s.add(lbl)
        s.commit()
    r_ok = await client.put("/api/v1/review/rounds/rr_ho_two/cursor", json={"current_index": 2, "status": "completed"})
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "completed"


@pytest.mark.asyncio
async def test_holdout_sample_reuses_matching_row_counts_and_resamples_on_change(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify POST /review/holdout-sample reuses existing holdout when normalized row counts match and resamples when counts change."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (unique_id VARCHAR, name VARCHAR); INSERT INTO src_people VALUES ('1', 'Ada'), ('2', 'Ada'), ('3', 'Bob')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1', '2', 5.0), ('1', '3', -5.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "people", "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
            "seed": 42,
        }
    )
    temp_project_store.update_table_count("src_people", 3)

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h_ho_rc",
                applied=True,
                settings_json={"link_type": "dedupe_only"},
            )
        )
        s.add(LabelSet(id="ls_ho_rc", name="HoldoutRC", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_ho_rc_1",
                label_set_id="ls_ho_rc",
                model_in_version="v0001",
                status="completed",
                record_ids_json=["People:::1:::People:::2"],
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "n_per_band": 10,
                    "seed": 42,
                    "blocking_hash": "h_ho_rc",
                    "source_row_counts": {"PEOPLE": 3, "ignored_bool": True, "ignored_str": "x", "": 9},
                },
            )
        )
        s.commit()

    r_reuse = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 10, "seed": 42})
    assert r_reuse.status_code == 200
    assert r_reuse.json()["round_id"] == "rr_ho_rc_1"
    assert "Reused" in r_reuse.json()["message"]

    con.execute("INSERT INTO src_people VALUES ('4', 'Cara')")
    temp_project_store.update_table_count("src_people", 4)
    r_new = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 10, "seed": 42})
    assert r_new.status_code == 200
    assert r_new.json()["round_id"] != "rr_ho_rc_1"
    assert r_new.json()["message"] == "Holdout measuring sample ready"


@pytest.mark.asyncio
async def test_auto_label_holdout_partial_complete_and_empty_vs_human_round(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify POST /review/rounds/{id}/auto-label completes holdouts only when all pairs are labeled (or empty), keeping partial holdouts in_progress."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ent (unique_id VARCHAR, name VARCHAR, cluster VARCHAR); INSERT INTO src_ent VALUES ('1', 'Ada', 'c1'), ('2', 'Ada', 'c1'), ('3', 'Bob', NULL)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "ent", "unique_id_col": "unique_id", "truth_col": "cluster"}],
            "link_mode": "dedupe_only",
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_ho_al", name="HoAL", kind="holdout"),
                LabelSet(id="ls_hu_al", name="HuAL", kind="human"),
                ModelVersion(version="v0001", kind="em", blocking_hash="h_al", applied=True),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ho_part",
                    label_set_id="ls_ho_al",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=["1:2", "1:3"],
                ),
                ReviewRound(
                    id="rr_ho_full",
                    label_set_id="ls_ho_al",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=["1:2"],
                ),
                ReviewRound(
                    id="rr_ho_zero",
                    label_set_id="ls_ho_al",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=[],
                ),
                ReviewRound(
                    id="rr_hu_part",
                    label_set_id="ls_hu_al",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=["1:2", "1:3"],
                ),
            ]
        )
        s.commit()

    r_part = await client.post("/api/v1/review/rounds/rr_ho_part/auto-label")
    assert r_part.status_code == 200
    assert (r_part.json()["current_index"], r_part.json()["status"]) == (1, "in_progress")

    r_full = await client.post("/api/v1/review/rounds/rr_ho_full/auto-label")
    assert r_full.status_code == 200
    assert (r_full.json()["current_index"], r_full.json()["status"]) == (1, "completed")

    r_zero = await client.post("/api/v1/review/rounds/rr_ho_zero/auto-label")
    assert r_zero.status_code == 200
    assert (r_zero.json()["current_index"], r_zero.json()["status"]) == (0, "completed")

    r_hu = await client.post("/api/v1/review/rounds/rr_hu_part/auto-label")
    assert r_hu.status_code == 200
    assert (r_hu.json()["current_index"], r_hu.json()["status"]) == (2, "ready_to_retrain")

    with temp_project_store.get_sqlite_session() as s:
        rr_p, rr_f, rr_z = (
            s.get(ReviewRound, "rr_ho_part"),
            s.get(ReviewRound, "rr_ho_full"),
            s.get(ReviewRound, "rr_ho_zero"),
        )
        assert rr_p is not None
        assert rr_p.finished_at is None
        assert rr_f is not None
        assert rr_f.finished_at is not None
        assert rr_z is not None
        assert rr_z.finished_at is not None


@pytest.mark.asyncio
async def test_holdout_cursor_boundaries_norow_fallback_and_autolabel_edge_counts(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, temp_project_store: ProjectStore
) -> None:
    """Verify cursor completion boundaries, count-query None fallback, holdout retry, and 1-target / over-labeled auto-label completion."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ent (unique_id VARCHAR, name VARCHAR, cluster VARCHAR); INSERT INTO src_ent VALUES ('1', 'Ada', 'c1'), ('2', 'Ada', 'c1'), ('3', 'Bob', NULL)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "ent", "unique_id_col": "unique_id", "truth_col": "cluster"}],
            "link_mode": "dedupe_only",
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_ho_b", name="HoB", kind="holdout"),
                ModelVersion(version="v0001", kind="em", blocking_hash="h_hb", applied=True),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_1_ok",
                    label_set_id="ls_ho_b",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=["a:11:a:12"],
                ),
                ReviewRound(
                    id="rr_part_dec",
                    label_set_id="ls_ho_b",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=["a:13:a:14", "a:15:a:16"],
                ),
                ReviewRound(
                    id="rr_over_dec",
                    label_set_id="ls_ho_b",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=["a:17:a:18"],
                ),
                ReviewRound(
                    id="rr_norow",
                    label_set_id="ls_ho_b",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=["a:21:a:22"],
                ),
                ReviewRound(
                    id="rr_al_1z",
                    label_set_id="ls_ho_b",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=["1:3"],
                ),
                ReviewRound(
                    id="rr_al_over",
                    label_set_id="ls_ho_b",
                    model_in_version="v0001",
                    status="in_progress",
                    record_ids_json=["1:2"],
                ),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    id="lb_1",
                    label_set_id="ls_ho_b",
                    round_id="rr_1_ok",
                    uid_l="11",
                    src_l="a",
                    uid_r="12",
                    src_r="a",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    id="lb_pd",
                    label_set_id="ls_ho_b",
                    round_id="rr_part_dec",
                    uid_l="13",
                    src_l="a",
                    uid_r="14",
                    src_r="a",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    id="lb_o1",
                    label_set_id="ls_ho_b",
                    round_id="rr_over_dec",
                    uid_l="17",
                    src_l="a",
                    uid_r="18",
                    src_r="a",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    id="lb_o2",
                    label_set_id="ls_ho_b",
                    round_id="rr_over_dec",
                    uid_l="19",
                    src_l="a",
                    uid_r="20",
                    src_r="a",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    id="lb_alo",
                    label_set_id="ls_ho_b",
                    round_id="rr_al_over",
                    uid_l="2",
                    src_l="ent",
                    uid_r="3",
                    src_r="ent",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        s.commit()

    assert (
        await client.put("/api/v1/review/rounds/rr_1_ok/cursor", json={"current_index": 1, "status": "completed"})
    ).status_code == 200
    assert (
        await client.put("/api/v1/review/rounds/rr_over_dec/cursor", json={"current_index": 1, "status": "completed"})
    ).status_code == 200
    r_pd = await client.put(
        "/api/v1/review/rounds/rr_part_dec/cursor", json={"current_index": 1, "status": "completed"}
    )
    assert (r_pd.status_code, r_pd.json()["code"]) == (409, "HOLDOUT_INCOMPLETE")

    r_1z = await client.post("/api/v1/review/rounds/rr_al_1z/auto-label")
    assert (r_1z.status_code, r_1z.json()["current_index"], r_1z.json()["status"]) == (200, 0, "in_progress")
    r_al_ov = await client.post("/api/v1/review/rounds/rr_al_over/auto-label")
    assert (r_al_ov.status_code, r_al_ov.json()["status"]) == (200, "completed")

    orig_exec = Session.execute

    class _NoneRowResult:
        def fetchone(self) -> None:
            return None

    def _exec_none_labels(self: Session, stmt: Any, *args: Any, **kwargs: Any) -> Any:
        if "FROM labels_current" in str(stmt):
            return _NoneRowResult()
        return orig_exec(self, stmt, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Session, "execute", _exec_none_labels)
        r_nr = await client.put(
            "/api/v1/review/rounds/rr_norow/cursor", json={"current_index": 1, "status": "completed"}
        )
    assert (r_nr.status_code, r_nr.json()["code"]) == (409, "HOLDOUT_INCOMPLETE")
    assert "0 of 1 pairs annotated (0 decided)" in r_nr.json()["detail"]


@pytest.mark.asyncio
async def test_holdout_sample_retries_on_transient_sqlite_lock(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, temp_project_store: ProjectStore
) -> None:
    """Verify POST /review/holdout-sample retries when holdout set/round creation hits a transient database lock."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (unique_id VARCHAR, name VARCHAR); INSERT INTO src_people VALUES ('1', 'Ada'), ('2', 'Ada')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1', '2', 4.5)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "people", "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
            "seed": 42,
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h_retry",
                applied=True,
                settings_json={"link_type": "dedupe_only"},
            )
        )
        s.commit()

    orig_flush = Session.flush
    calls = 0

    def _flaky_flush(self: Session, *args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OperationalError("FLUSH", {}, sqlite3.OperationalError("database is locked"))
        orig_flush(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Session, "flush", _flaky_flush)
        r = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 10, "seed": 42})
    assert r.status_code == 200
    assert calls >= 2


@pytest.mark.asyncio
async def test_ticket_store_project_binding_stage_invalidation_and_worksheet_null_byte_guard(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify T6-04, P7-A6-01, PA4-A6-02, and PA2-A1-01 across split review router modules."""
    from fused_engine.storage.models import Meta
    from fused_engine.storage.store import ProjectStore as RuntimeProjectStore

    # 1) T6-04: ticket issued for Project A cannot be consumed against Project B and is cleared on project switch
    tk_a = (await client.get("/api/v1/review/tool-ticket", params={"record_id": "1:2"})).json()
    with RuntimeProjectStore(tmp_path / "other_project_b") as store_b:
        store_b.initialize_layout("ProjectB")
        with pytest.raises(HTTPException) as exc_b:
            get_tool_page(tk_a["ticket_id"], store=store_b)
        assert exc_b.value.status_code == 401

        set_active_store(temp_project_store)
        tk_a2 = issue_tool_ticket(record_id="3:4")
        set_active_store(store_b)
        tk_b = issue_tool_ticket(record_id="5:6")
        set_active_store(temp_project_store)
        with pytest.raises(HTTPException) as exc_purged:
            get_tool_page(tk_a2.ticket_id, store=temp_project_store)
        assert exc_purged.value.status_code == 401
        ticket_store.clear()
        with pytest.raises(HTTPException):
            get_tool_page(tk_b.ticket_id, store=store_b)

    # 2) P7-A6-01: _invalidate_label_stages keeps locked/ready dashboard untouched and marks done stages stale
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_stg", name="StageSet", kind="human"))
        meta = s.get(Meta, 1)
        assert meta is not None
        meta.stage_state_json = {
            "training": {"status": "done"},
            "dashboard": {"status": "locked"},
            "export": {"status": "ready"},
        }
        s.add(meta)
        s.commit()

    r_lbl = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_stg",
            "uid_l": "1",
            "src_l": "a",
            "uid_r": "2",
            "src_r": "a",
            "clerical_match_score": 1.0,
        },
    )
    assert r_lbl.status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        meta_after = s.get(Meta, 1)
        assert meta_after is not None
        st_json = meta_after.stage_state_json or {}
        assert st_json["training"]["status"] == "stale"
        assert st_json["dashboard"]["status"] == "locked"
        assert st_json["export"]["status"] == "ready"

    # 3) PA2-A1-01 + PA4-A6-02: worksheet export rejects null bytes via shared deps validator & .parquet dirs in review/ are ignored
    (temp_project_store.project_dir / "review" / "round_fake_candidates.parquet").mkdir(parents=True, exist_ok=True)
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        s.add(
            ReviewRound(
                id="rr_ws_null",
                label_set_id="ls_stg",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["1:2"],
            )
        )
        s.commit()
    r_null = await client.post(
        "/api/v1/review/rounds/rr_ws_null/export-worksheet",
        json={"destination_path": "bad\x00name.csv", "format": "csv"},
    )
    assert (r_null.status_code, r_null.json()["code"]) == (422, "INVALID_WORKSHEET_EXPORT")


@pytest.mark.asyncio
async def test_review_labels_and_tickets_guards_capacity_and_bridge_synthesis(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Cover label submit/import error branches, TicketStore eviction/store_identity, and bridge cluster synthesis."""
    from fused_engine.api.routers.review import TicketStore, store_identity
    from fused_engine.storage.models import BridgeResolution, Job

    assert store_identity(None) is None
    ts_cap = TicketStore(max_capacity=2)
    t1, _ = ts_cap.issue_ticket_with_nonce("1:2")
    ts_cap.issue_ticket_with_nonce("2:3")
    t3, _ = ts_cap.issue_ticket_with_nonce("3:4")
    assert ts_cap.validate_and_consume(t1) is None
    assert ts_cap.validate_and_consume(t3) is not None

    # submit_label guards: self-pair 400, missing label_set 404, missing round 404
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_cov", name="CovSet", kind="human"))
        s.commit()
    assert (
        await client.post(
            "/api/v1/review/labels",
            json={
                "label_set_id": "ls_cov",
                "uid_l": "1",
                "src_l": "a",
                "uid_r": "1",
                "src_r": "src_a",
                "clerical_match_score": 1.0,
            },
        )
    ).status_code == 400
    assert (
        await client.post(
            "/api/v1/review/labels",
            json={
                "label_set_id": "no_such_ls",
                "uid_l": "1",
                "src_l": "a",
                "uid_r": "2",
                "src_r": "a",
                "clerical_match_score": 1.0,
            },
        )
    ).status_code == 404
    assert (
        await client.post(
            "/api/v1/review/labels",
            json={
                "label_set_id": "ls_cov",
                "round_id": "no_such_rr",
                "uid_l": "1",
                "src_l": "a",
                "uid_r": "2",
                "src_r": "a",
                "clerical_match_score": 1.0,
            },
        )
    ).status_code == 404

    # import_labels guards: empty json 422, missing round 404, conflicting scores 422, new holdout set creation
    empty_json = tmp_path / "empty.json"
    empty_json.write_text("", encoding="utf-8")
    assert (await client.post("/api/v1/review/labels/import", json={"file_path": str(empty_json)})).status_code == 422

    conflict_csv = tmp_path / "conflict.csv"
    conflict_csv.write_text("unique_id_l,unique_id_r,clerical_match_score\n1,2,1.0\n2,1,0.0\n", encoding="utf-8")
    assert (await client.post("/api/v1/review/labels/import", json={"file_path": str(conflict_csv)})).status_code == 422

    ok_csv = tmp_path / "ho_fresh.csv"
    ok_csv.write_text("unique_id_l,unique_id_r,clerical_match_score\n1,2,1.0\n", encoding="utf-8")
    assert (
        await client.post("/api/v1/review/labels/import", json={"file_path": str(ok_csv), "round_id": "missing_rr"})
    ).status_code == 404
    r_ho_new = await client.post(
        "/api/v1/review/labels/import",
        json={"file_path": str(ok_csv), "kind": "holdout", "label_set_name": "BrandNewHoldout"},
    )
    assert r_ho_new.status_code == 200
    assert r_ho_new.json()["imported_count"] == 1

    # Bridge synthesis from clusters table when scored_pairs is absent + score_pairs_wide exception fallback
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_a VALUES ('1', 'Ada'), ('2', 'Grace')"
    )
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'a:1'), ('c2', 'a:2')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "truth_col": "secret_tc",
            "sources": [{"name": "a", "unique_id_col": "unique_id"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(Job(id="j_br", kind="match_incremental", status="done"))
        s.flush()
        s.add(
            BridgeResolution(
                id="br_syn_1",
                incremental_job_id="j_br",
                uid="a:1",
                src="a",
                candidate_cluster_ids_json=[{"id": "c2", "weight": 3.5}],
                status="pending",
            )
        )
        s.commit()

    with patch("fused_engine.api.routers.review.score_pairs_wide", side_effect=RuntimeError("wide_boom")):
        tk_syn = (
            await client.get("/api/v1/review/tool-ticket", params={"record_id": "a:1", "queue_source": "bridge"})
        ).json()
        pg_syn = await client.get(tk_syn["url"])
    assert pg_syn.status_code == 200

    # Bare-UID lookup seeding from scored_pairs with anchor_uid when input_tables have no matching UIDs
    con.execute(
        "CREATE TABLE scored_pairs (anchor_uid VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('999', '999', '998', 2.5)"
    )
    tk_bare = (await client.get("/api/v1/review/tool-ticket", params={"record_id": "999:998"})).json()
    assert (await client.get(tk_bare["url"])).status_code == 200
    tk_bare2 = (await client.get("/api/v1/review/tool-ticket", params={"record_id": "999"})).json()
    assert (await client.get(tk_bare2["url"])).status_code == 200


@pytest.mark.asyncio
async def test_holdout_sample_multisource_link_and_dedupe_blocking_hash_and_same_path_reopen_ticket(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify 2-source link_and_dedupe holdout-sample resolves pairs/{H_ld} with Band 0 N_0 and same-path project reopen invalidates tickets."""
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.api.routers.review import store_identity
    from fused_engine.predict import compute_blocking_hash
    from fused_engine.storage.store import ProjectStore as RuntimeProjectStore

    # 1) Closing and recreating a project at the exact same folder path invalidates prior tickets
    same_dir = tmp_path / "recreated_proj"
    with RuntimeProjectStore(same_dir) as st1:
        st1.initialize_layout("ProjV1")
        id1 = store_identity(st1)
        set_active_store(st1)
        tk_old = issue_tool_ticket(record_id="1:2")
    shutil.rmtree(same_dir, ignore_errors=True)
    with RuntimeProjectStore(same_dir) as st2:
        st2.initialize_layout("ProjV2")
        id2 = store_identity(st2)
        assert id1 != id2
        with pytest.raises(HTTPException) as exc_reopen:
            get_tool_page(tk_old.ticket_id, store=st2)
        assert exc_reopen.value.status_code == 401
    set_active_store(temp_project_store)

    # 2) 2-source link_and_dedupe holdout-sample finds pairs/{H_ld}, preserves Band 0 N_0, and stores blocking_hash == H_ld
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, surname VARCHAR); INSERT INTO src_a VALUES ('1', 'Smith'), ('2', 'Smith')"
    )
    con.execute(
        "CREATE TABLE src_b (unique_id VARCHAR, surname VARCHAR); INSERT INTO src_b VALUES ('10', 'Smith'), ('20', 'Smith')"
    )
    rules = ["l.surname = r.surname"]
    comp = {
        "output_column_name": "surname",
        "comparison_levels": [
            {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"surname_l" = "surname_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    h_ld = compute_blocking_hash(con, {"a": "src_a", "b": "src_b"}, rules, link_type="link_and_dedupe")
    h_lo = compute_blocking_hash(con, {"a": "src_a", "b": "src_b"}, rules, link_type="link_only")
    assert h_ld != h_lo

    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_and_dedupe",
            "active_blocking_hash": h_lo,
            "sources": [{"name": "a", "unique_id_col": "unique_id"}, {"name": "b", "unique_id_col": "unique_id"}],
            "blocking": rules,
            "comparisons": [comp],
            "seed": 42,
        }
    )
    bdir = temp_project_store.pairs_dir / h_ld / "blocked"
    sdir = temp_project_store.pairs_dir / h_ld / "scored" / "v0001"
    bdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    # 3 total blocked pairs (2 unscored below -4.0 -> Band 0 N_0 = 2; 1 scored at +5.0 -> Band 3 = 1)
    pq.write_table(
        pa.table({"join_key_l": ["a-__-1", "a-__-1", "a-__-2"], "join_key_r": ["b-__-10", "a-__-2", "b-__-20"]}),
        bdir / "blocked_1_1.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["a"],
                "unique_id_l": ["1"],
                "source_dataset_r": ["b"],
                "unique_id_r": ["10"],
                "match_weight": [5.0],
            }
        ),
        sdir / "scored_0.parquet",
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash=h_lo,
                applied=True,
                threshold_weight=0.0,
                settings_json={
                    "link_type": "link_and_dedupe",
                    "blocking_rules_to_generate_predictions": rules,
                    "comparisons": [comp],
                },
            )
        )
        s.commit()

    r_ho = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 5, "seed": 42})
    assert r_ho.status_code == 200
    body = r_ho.json()
    assert body["status"] == "ready"
    assert body["N_h"][0] == 2
    assert body["round"]["metrics_delta"]["blocking_hash"] == h_ld

    r_reuse = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 5, "seed": 42})
    assert r_reuse.status_code == 200
    assert r_reuse.json()["round_id"] == body["round_id"]
    assert "Reused" in r_reuse.json()["message"]


@pytest.mark.asyncio
async def test_m04_tool_ticket_origin_binding_and_csp_dev_mode_gate(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify M-04: prod CSP restricts frame-ancestors to tauri.localhost, dev mode adds local origins, and tool-ticket validates/binds Origin."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_m04 (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_m04 VALUES ('1', 'Ada'), ('2', 'Ada')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "m04", "unique_id_col": "unique_id"}],
        }
    )

    monkeypatch.delenv("FUSE_DEV_MODE", raising=False)
    monkeypatch.delenv("FUSED_FRONTEND_PORT", raising=False)

    # Absent Origin defaults to http://tauri.localhost; prod CSP excludes localhost/127.0.0.1
    r_def = await client.get("/api/v1/review/tool-ticket", params={"record_id": "1:2"})
    assert r_def.status_code == 200
    pg_def = await client.get(r_def.json()["url"])
    csp_prod = pg_def.headers["content-security-policy"]
    assert csp_prod.endswith("frame-ancestors http://tauri.localhost https://tauri.localhost")
    assert "localhost:5173" not in csp_prod
    assert "127.0.0.1" not in csp_prod
    assert 'const FUSE_PARENT_ORIGIN = "http://tauri.localhost"' in pg_def.text

    # Allowed https://tauri.localhost binds FUSE_PARENT_ORIGIN
    r_https = await client.get(
        "/api/v1/review/tool-ticket", params={"record_id": "1:2"}, headers={"Origin": "https://tauri.localhost/"}
    )
    assert r_https.status_code == 200
    pg_https = await client.get(r_https.json()["url"])
    assert 'const FUSE_PARENT_ORIGIN = "https://tauri.localhost"' in pg_https.text

    # Disallowed origins rejected with 403 in prod (including localhost:5173 when FUSE_DEV_MODE != '1')
    for bad_origin in ("https://evil.example", "null", "http://localhost:5173"):
        r_bad = await client.get(
            "/api/v1/review/tool-ticket", params={"record_id": "1:2"}, headers={"Origin": bad_origin}
        )
        assert r_bad.status_code == 403

    # FUSE_DEV_MODE=1 + FUSED_FRONTEND_PORT=4173 permits Vite/Playwright origins and appends to frame-ancestors
    monkeypatch.setenv("FUSE_DEV_MODE", "1")
    monkeypatch.setenv("FUSED_FRONTEND_PORT", "4173")
    r_dev = await client.get(
        "/api/v1/review/tool-ticket", params={"record_id": "1:2"}, headers={"Origin": "http://127.0.0.1:4173"}
    )
    assert r_dev.status_code == 200
    pg_dev = await client.get(r_dev.json()["url"])
    csp_dev = pg_dev.headers["content-security-policy"]
    for dev_anc in ("http://localhost:5173", "http://127.0.0.1:1420", "http://127.0.0.1:4173", "http://localhost:4173"):
        assert dev_anc in csp_dev
    assert 'const FUSE_PARENT_ORIGIN = "http://127.0.0.1:4173"' in pg_dev.text
    assert (
        await client.get(
            "/api/v1/review/tool-ticket", params={"record_id": "1:2"}, headers={"Origin": "https://evil.example"}
        )
    ).status_code == 403


@pytest.mark.asyncio
async def test_f001_review_holdout_and_tickets_reject_nonexistent_model_version(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-001: holdout-sample, tool-ticket, and tool page return 404 MODEL_NOT_FOUND for nonexistent explicit model_version."""
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, settings_json={}, applied=True))
        s.commit()

    r_ho = await client.post("/api/v1/review/holdout-sample", json={"model_version": "v999"})
    assert r_ho.status_code == 404
    assert r_ho.json()["code"] == "MODEL_NOT_FOUND"

    r_tk = await client.get("/api/v1/review/tool-ticket", params={"record_id": "1:2", "model_version": "v999"})
    assert r_tk.status_code == 404
    assert r_tk.json()["code"] == "MODEL_NOT_FOUND"

    from fused_engine.api.routers.review_tickets import store_identity

    forged_tid, _ = ticket_store.issue_ticket_with_nonce(
        "1:2", model_version="v999", project_key=store_identity(temp_project_store)
    )
    r_pg = await client.get(f"/api/v1/review/tool/{forged_tid}")
    assert r_pg.status_code == 404
    assert r_pg.json()["code"] == "MODEL_NOT_FOUND"


@pytest.mark.asyncio
async def test_review_rounds_ltt_band_oasis_sampling_pruning_and_chain_model(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify LTT clerical band filtering/422, OASIS active sampling with seen exclusions, candidate pruning, and model chaining."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('1','Ada'),('2','Ada'),('3','Bob'),('4','Bob'),('5','Cat')"
    )
    con.execute(
        "CREATE TABLE src_b (unique_id VARCHAR, name VARCHAR); INSERT INTO src_b VALUES ('10','Ada'),('20','Ada'),('30','Bob'),('40','Bob'),('50','Cat')"
    )
    pool_dir = temp_project_store.pairs_dir / "h_rev" / "pool"
    scored_dir = temp_project_store.pairs_dir / "h_rev" / "scored" / "v10"
    pool_dir.mkdir(parents=True, exist_ok=True)
    scored_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["a", "a", "a", "a"],
                "unique_id_l": ["1", "2", "3", "4"],
                "source_dataset_r": ["b", "b", "b", "b"],
                "unique_id_r": ["10", "20", "30", "40"],
                "match_weight": [3.0, 0.0, -3.0, 1.0],
                "match_probability": [0.9, 0.5, 0.1, 0.67],
            }
        ),
        pool_dir / "review_pool_v10.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["a", "a", "a", "a"],
                "unique_id_l": ["1", "2", "3", "4"],
                "source_dataset_r": ["b", "b", "b", "b"],
                "unique_id_r": ["10", "20", "30", "40"],
                "match_weight": [3.0, 0.0, -3.0, 1.0],
            }
        ),
        scored_dir / "scored_v10.parquet",
    )
    pq.write_table(pa.table({"unique_id_l": pa.array([], type=pa.string())}), scored_dir / "empty.parquet")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "active_blocking_hash": "h_rev",
            "sources": [{"name": "a", "unique_id_col": "unique_id"}, {"name": "b", "unique_id_col": "unique_id"}],
            "ltt": {"enabled": True, "certified": True, "lower_threshold": 0.4, "upper_threshold": 0.7},
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all([LabelSet(id="ls_h1", name="H1", kind="human"), LabelSet(id="ls_imp", name="Imp", kind="imported")])
        s.add_all(
            [
                ModelVersion(version="v2", kind="em", blocking_hash="h_rev", threshold_weight=0.0, applied=True),
                ModelVersion(
                    version="v10",
                    kind="em",
                    blocking_hash="h_rev",
                    threshold_weight=0.0,
                    applied=False,
                    metrics_json={
                        "suspicious_uids": ["4"],
                        "cluster_metrics": {"suspicious_clusters": [{"bridge_edges": [["1", "10"], ["solo"]]}]},
                    },
                ),
                ModelVersion(version="v99", kind="em", blocking_hash="h_rev", threshold_weight=0.0, applied=False),
            ]
        )
        s.flush()
        s.add(
            ReviewRound(
                id="rr_prior_done",
                label_set_id="ls_h1",
                model_in_version="v2",
                model_out_version="v10",
                status="completed",
                record_ids_json=["a:1:b:10"],
            )
        )
        s.add(
            ReviewRound(
                id="rr_prior_abort",
                label_set_id="ls_h1",
                model_in_version="v2",
                model_out_version="v99",
                status="aborted",
                record_ids_json=["a:2"],
            )
        )
        s.add(
            Label(
                label_set_id="ls_imp",
                uid_l="3",
                src_l="a",
                uid_r="30",
                src_r="b",
                clerical_match_score=0.0,
                reviewer="imp",
                queue_source="import",
            )
        )
        s.commit()

    stale_cand = temp_project_store.project_dir / "review" / "round_rr_prior_done_candidates.parquet"
    stale_cand.parent.mkdir(parents=True, exist_ok=True)
    stale_cand.write_bytes(b"stale")

    r_oasis = await client.post(
        "/api/v1/review/rounds",
        json={"label_set_id": "ls_h1", "sample_size": 3, "sampling_strategy": "oasis", "ltt_clerical_only": True},
    )
    assert r_oasis.status_code == 200
    body = r_oasis.json()
    assert body["model_in_version"] == "v10"
    assert body["is_holdout"] is False
    assert body["labeled_count"] == 0
    assert body["oasis_metrics"] is not None
    assert not stale_cand.exists()
    assert "a:1:b:10" not in body["record_ids"]
    assert "a:3:b:30" not in body["record_ids"]
    assert (temp_project_store.project_dir / "review" / f"round_{body['id']}_candidates.parquet").is_file()

    temp_project_store.update_config(
        lambda c: c.update({"ltt": {"enabled": True, "certified": True, "tau_lo": 0.95, "tau_hi": 0.99}})
    )
    r_ltt_empty = await client.post(
        "/api/v1/review/rounds", json={"label_set_id": "ls_h1", "sample_size": 2, "ltt_clerical_only": True}
    )
    assert r_ltt_empty.status_code == 422
    assert r_ltt_empty.json()["code"] == "LTT_CLERICAL_ZONE_EMPTY"

    r_list = await client.get("/api/v1/review/rounds", params={"label_set_id": "ls_h1"})
    assert r_list.status_code == 200
    assert any(r["oasis_metrics"] is not None for r in r_list.json())


@pytest.mark.asyncio
async def test_review_rounds_cursor_retrain_holdout_guards_and_weight_prob_sources(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify round cursor backup/completion guards, retrain holdout 409, holdout-sample validation/reuse, and prob-only pools."""
    from fused_engine.jobs.manager import job_manager

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_s (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s VALUES ('1','Ada'),('2','Ada'),('3','Bob'),('4','Bob')"
    )
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
        "INSERT INTO review_pool VALUES ('1','2',0.9), ('3','4',0.5), ('1','3',1.0), ('2','4',0.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "s", "unique_id_col": "unique_id"}],
            "ltt": {"enabled": False, "certified": True, "lower_threshold": 0.1, "upper_threshold": 0.9},
        }
    )

    ls_ho = (await client.post("/api/v1/review/label-sets", json={"name": "HO_Set", "kind": "holdout"})).json()
    ls_hu = (await client.post("/api/v1/review/label-sets", json={"name": "HU_Set", "kind": "human"})).json()
    assert len((await client.get("/api/v1/review/label-sets")).json()) >= 2

    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h_p", threshold_weight=0.0, applied=True))
        s.commit()

    r_ho_forbid = await client.post("/api/v1/review/rounds", json={"label_set_id": ls_ho["id"], "sample_size": 2})
    assert r_ho_forbid.status_code == 409
    assert r_ho_forbid.json()["code"] == "HOLDOUT_ACTIVE_ROUND_FORBIDDEN"

    r_prob_oasis = await client.post(
        "/api/v1/review/rounds",
        json={"label_set_id": ls_hu["id"], "sample_size": 2, "sampling_strategy": "oasis", "ltt_clerical_only": True},
    )
    assert r_prob_oasis.status_code == 200

    con.execute(
        "CREATE OR REPLACE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO review_pool VALUES ('1','2',2.2), ('3','4',0.0), ('1','3',5.0), ('2','4',-5.0)"
    )
    r_cte = await client.post(
        "/api/v1/review/rounds", json={"label_set_id": ls_hu["id"], "sample_size": 3, "ltt_clerical_only": True}
    )
    assert r_cte.status_code == 200
    rr_id = r_cte.json()["id"]

    backup_calls: list[int] = []
    monkeypatch.setattr(temp_project_store, "backup_sqlite", lambda: backup_calls.append(1))
    assert (await client.put("/api/v1/review/rounds/missing_rr/cursor", json={"current_index": 0})).status_code == 404
    assert (
        await client.put(f"/api/v1/review/rounds/{rr_id}/cursor", json={"current_index": 1, "status": "in_progress"})
    ).status_code == 200
    assert backup_calls == []
    r_comp = await client.put(f"/api/v1/review/rounds/{rr_id}/cursor", json={"current_index": 2, "status": "completed"})
    assert r_comp.status_code == 200
    assert r_comp.json()["finished_at"] is not None
    assert len(backup_calls) == 1

    monkeypatch.setattr(job_manager, "submit_job", lambda **_kw: "j_ret_1")
    r_ret_ok = await client.post(
        f"/api/v1/review/rounds/{rr_id}/retrain", params={"exclude_suspected_mislabels": "true"}
    )
    assert r_ret_ok.status_code == 202
    assert r_ret_ok.json()["job_id"] == "j_ret_1"

    assert (await client.post("/api/v1/review/rounds/missing_rr/retrain")).status_code == 404


@pytest.mark.asyncio
async def test_review_holdout_sample_guards_and_force_resample(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify holdout-sample cutpoint validation, missing pipeline config 409, incomplete/retrain 409s, and force_resample."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_s (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s VALUES ('1','Ada'),('2','Ada'),('3','Bob'),('4','Bob')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "s", "unique_id_col": "unique_id"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h_p", threshold_weight=0.0, applied=True))
        s.commit()

    for bad_cuts in ([-1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 2.0, 1.0]):
        assert (await client.post("/api/v1/review/holdout-sample", json={"cutpoints": bad_cuts})).status_code == 422

    r_no_cfg = await client.post("/api/v1/review/holdout-sample")
    assert r_no_cfg.status_code == 409
    assert r_no_cfg.json()["code"] == "MISSING_PIPELINE_CONFIG"

    con.execute(
        "CREATE TABLE blocked_pairs (join_key_l VARCHAR, join_key_r VARCHAR); "
        "INSERT INTO blocked_pairs VALUES ('s-__-1','s-__-2'), ('s-__-1','s-__-3'), ('s-__-2','s-__-4')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('s','1','s','2',5.0),('s','1','s','3',-5.0)"
    )
    r_ho_ready = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 1, "seed": 42})
    assert r_ho_ready.status_code == 200
    ho_id = r_ho_ready.json()["round_id"]

    r_ho_inc = await client.put(
        f"/api/v1/review/rounds/{ho_id}/cursor", json={"current_index": 1, "status": "completed"}
    )
    assert r_ho_inc.status_code == 409
    assert r_ho_inc.json()["code"] == "HOLDOUT_INCOMPLETE"

    r_ho_ret = await client.post(f"/api/v1/review/rounds/{ho_id}/retrain")
    assert r_ho_ret.status_code == 409
    assert r_ho_ret.json()["code"] == "HOLDOUT_RETRAIN_FORBIDDEN"

    r_ho_force = await client.post(
        "/api/v1/review/holdout-sample", json={"n_per_band": 2, "seed": 43, "force_resample": True}
    )
    assert r_ho_force.status_code == 200
    assert r_ho_force.json()["round_id"] != ho_id


def test_review_rounds_dedup_format_batch_and_in_memory_fallback(temp_project_store: ProjectStore) -> None:
    """Verify dedup_and_format_batch deduplication/truncation, single-source seen UIDs, and OASIS with human labels."""
    from fused_engine.api.routers.review_rounds import dedup_and_format_batch

    batch: list[dict[str, Any]] = [
        {"unique_id": "1", "source_dataset": "src_a", "best_candidate_id": "2", "best_candidate_src": "norm_b"},
        {"unique_id": "2", "source_dataset": "b", "best_candidate_id": "1", "best_candidate_src": "a"},
        {
            "unique_id": "u:colon",
            "source_dataset": "default",
            "best_candidate_id": "9",
            "best_candidate_src": "default",
        },
        {"unique_id": "solo", "source_dataset": "default", "best_candidate_id": None, "best_candidate_src": None},
    ]
    dedup, ids = dedup_and_format_batch(batch, sample_size=2)
    assert len(dedup) == 2
    assert ids == ["src_a:1:norm_b:2", "default:u:colon:default:9"]
    dedup_all, ids_all = dedup_and_format_batch(batch, sample_size=4)
    assert len(dedup_all) == 3
    assert ids_all[-1] == "solo"

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_s (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s VALUES ('1','Ada'),('2','Ada'),('3','Bob')"
    )
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO review_pool VALUES ('1','2',2.0),('2','3',-1.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "s", "unique_id_col": "unique_id"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_s1", name="S1", kind="human"))
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, threshold_weight=0.0, applied=True))
        s.flush()
        s.add(
            Label(
                label_set_id="ls_s1",
                uid_l="1",
                src_l="s",
                uid_r="2",
                src_r="s",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="manual",
            )
        )
        s.commit()

    rr = create_review_round(
        ReviewRoundCreateRequest(label_set_id="ls_s1", sample_size=2, sampling_strategy="oasis"),
        store=temp_project_store,
    )
    assert rr.record_ids == ["2:3"]
    assert rr.oasis_metrics is not None
    assert rr.oasis_metrics.sample_size == 1


@pytest.mark.asyncio
async def test_review_holdout_completion_benchmark_queue_and_oasis_topup(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify holdout completion after annotation, benchmark job queuing, and OASIS/CTE pass-2 top-up with seen UIDs."""
    from fused_engine.jobs.manager import job_manager

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_t (unique_id VARCHAR, name VARCHAR); INSERT INTO src_t VALUES ('1','Ada'),('2','Ada'),('3','Bob'),('4','Bob')"
    )
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO review_pool VALUES ('1','2',1.5), ('3','4',0.5)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "t", "unique_id_col": "unique_id"}],
            "blocking": ["l.name = r.name"],
            "comparisons": [{"output_column_name": "name", "comparison_levels": [{"sql_condition": "ELSE"}]}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_hu2", name="Hu2", kind="human"),
                LabelSet(id="ls_ho_empty", name="EmptyHO", kind="holdout"),
            ]
        )
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h_q", threshold_weight=0.0, applied=True))
        s.flush()
        s.add(
            Label(
                label_set_id="ls_hu2",
                uid_l="1",
                src_l="t",
                uid_r="2",
                src_r="t",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="manual",
            )
        )
        s.commit()

    r_top = await client.post(
        "/api/v1/review/rounds", json={"label_set_id": "ls_hu2", "sample_size": 2, "sampling_strategy": "oasis"}
    )
    assert r_top.status_code == 200
    assert r_top.json()["record_ids"] == ["3:4"]

    monkeypatch.setattr(job_manager, "submit_job", lambda **_kw: "j_bench_1")
    r_q = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 1, "seed": 7})
    assert r_q.status_code == 200
    assert r_q.json()["status"] == "queued"
    assert r_q.json()["job_id"] == "j_bench_1"
    assert r_q.json()["label_set_id"] == "ls_ho_empty"

    with temp_project_store.get_sqlite_session() as s:
        rr_ho = ReviewRound(
            id="rr_ho_comp",
            label_set_id="ls_ho_empty",
            model_in_version="v1",
            status="in_progress",
            record_ids_json=["1:2", "3:4"],
            metrics_delta_json={"kind": "holdout_4band", "cutpoints": [-4.0, 0.0, 4.0], "N_h": [1, 0, 0, 1]},
        )
        s.add(rr_ho)
        s.flush()
        s.add_all(
            [
                Label(
                    label_set_id="ls_ho_empty",
                    round_id="rr_ho_comp",
                    uid_l="1",
                    src_l="t",
                    uid_r="2",
                    src_r="t",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ho_empty",
                    round_id="rr_ho_comp",
                    uid_l="3",
                    src_l="t",
                    uid_r="4",
                    src_r="t",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        s.commit()

    r_done = await client.put(
        "/api/v1/review/rounds/rr_ho_comp/cursor", json={"current_index": 2, "status": "completed"}
    )
    assert r_done.status_code == 200
    assert r_done.json()["status"] == "completed"


@pytest.mark.asyncio
async def test_review_holdout_mismatch_matrix_ltt_invalid_and_in_memory_round(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify holdout reuse mismatch branches, invalid LTT config fallthroughs, NaN OASIS fallback, and in-memory rounds."""
    from fused_engine.jobs.manager import job_manager
    from fused_engine.storage.store import ProjectStore as RuntimeProjectStore

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_m (unique_id VARCHAR, name VARCHAR); "
        "INSERT INTO src_m VALUES ('1','Ada'),('2','Ada'),('3','Bob'),('4','Bob'),('5','Cat'),('6','Cat'),('7','Dan'),('8','Dan'),('9','Eve'),('10','Eve')"
    )
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO review_pool VALUES ('1','2',1.0),('3','4',1.0),('5','6',1.0),('7','8',1.0),('9','10',1.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "m", "unique_id_col": "unique_id"}],
            "blocking": ["l.name = r.name"],
            "comparisons": [{"output_column_name": "name", "comparison_levels": [{"sql_condition": "ELSE"}]}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [LabelSet(id="ls_ho_m", name="HO_M", kind="holdout"), LabelSet(id="ls_hu_m", name="HU_M", kind="human")]
        )
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h_new", threshold_weight=0.0, applied=True))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_ho_m",
                label_set_id="ls_ho_m",
                model_in_version="v1",
                status="completed",
                record_ids_json=["1:2"],
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "n_per_band": 1,
                    "seed": 42,
                    "blocking_hash": "h_old",
                },
            )
        )
        s.commit()

    monkeypatch.setattr(job_manager, "submit_job", lambda **_kw: "j_b_m")
    for payload in (
        {"cutpoints": [-3.0, 0.0, 3.0], "n_per_band": 1, "seed": 42},
        {"cutpoints": [-4.0, 0.0, 4.0], "n_per_band": 2, "seed": 42},
        {"cutpoints": [-4.0, 0.0, 4.0], "n_per_band": 1, "seed": 99},
        {"cutpoints": [-4.0, 0.0, 4.0], "n_per_band": 1, "seed": 42},
    ):
        r_m = await client.post("/api/v1/review/holdout-sample", json=payload)
        assert r_m.status_code == 200
        assert r_m.json()["status"] == "queued"

    for bad_ltt in (
        {"lower_threshold": 0.2, "upper_threshold": 0.8},
        {"enabled": True, "lower_threshold": True, "upper_threshold": 0.8},
        {"enabled": True, "lower_threshold": "bad", "upper_threshold": 0.8},
        {"enabled": True, "lower_threshold": 0.8, "upper_threshold": 0.2},
    ):
        temp_project_store.write_config({**temp_project_store.read_config(), "ltt": bad_ltt})
        r_ok = await client.post(
            "/api/v1/review/rounds", json={"label_set_id": "ls_hu_m", "sample_size": 1, "ltt_clerical_only": True}
        )
        assert r_ok.status_code == 200

    mem = RuntimeProjectStore(":memory:", in_memory=True)
    mem.initialize_layout("MemRev")
    mem_con = mem.get_duckdb_connection()
    mem_con.execute("CREATE TABLE src_m (unique_id VARCHAR); INSERT INTO src_m VALUES ('1'),('2')")
    mem_con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO review_pool VALUES ('1','2',1.0)"
    )
    mem.update_config(lambda c: c.update({"sources": [{"name": "m", "unique_id_col": "unique_id"}]}))
    with mem.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_mem", name="Mem", kind="human"))
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, threshold_weight=0.0, applied=True))
        s.commit()
    set_active_store(mem)
    try:
        r_mem = await client.post(
            "/api/v1/review/rounds", json={"label_set_id": "ls_mem", "sample_size": 1, "sampling_strategy": "oasis"}
        )
        assert r_mem.status_code == 200
        mem_con.execute("DELETE FROM review_pool")
        assert (
            await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_mem", "sample_size": 1})
        ).status_code == 422
    finally:
        set_active_store(temp_project_store)
        mem.close()


def test_review_common_pair_id_fragments_and_prefix_helpers() -> None:
    """Verify review_common prefix stripping, source discovery, and candidate_uid_fragments edge cases."""
    from fused_engine.api.routers.review_common import (
        candidate_uid_fragments,
        is_known_source_prefix,
        is_single_source_cfg,
        known_sources_from_cfg,
        source_variants,
        split_anchor_source_uid,
        strip_redundant_src_prefix,
        strip_src_norm_ci,
    )

    assert known_sources_from_cfg(
        {"sources": [{"name": ""}, {"alias": "  "}, "bad"]}, extra_sources=["", "  ", None, "crm"]
    ) >= {"default", "crm", "src_crm", "norm_crm"}
    assert is_single_source_cfg(None) is True
    assert is_single_source_cfg({"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}) is False
    assert (
        is_single_source_cfg(
            {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}, input_tables={"a": "src_a"}
        )
        is True
    )
    assert (
        is_single_source_cfg(
            {"link_mode": "link_only", "sources": [{"name": "a"}]}, input_tables={"a": "src_a", "b": "src_b"}
        )
        is False
    )

    assert strip_src_norm_ci(None) == ""
    assert strip_src_norm_ci("  NORM_SRC_Foo  ") == "foo"
    assert strip_redundant_src_prefix("crm", "123") == "123"
    assert strip_redundant_src_prefix("default", "crm:123") == "crm:123"
    assert strip_redundant_src_prefix("b", "a:123") == "a:123"
    assert strip_redundant_src_prefix("crm", "crm:") == "crm:"
    assert strip_redundant_src_prefix("src_crm", "norm_crm:123", known_uids={"other"}) == "123"
    assert "src_sales" in source_variants("Sales")

    assert candidate_uid_fragments("") == []
    assert candidate_uid_fragments("a:::b:::c") == ["a:::b:::c"]
    assert candidate_uid_fragments("crm:::crm:u1:::erp:::erp:u2:::tail") == [
        "crm:u1",
        "u1",
        "erp:u2:::tail",
        "u2:::tail",
    ]
    assert candidate_uid_fragments("01:23") == ["01:23", "01", "23"]
    assert candidate_uid_fragments(":lead") == [":lead"]
    assert candidate_uid_fragments("trail:") == ["trail:"]
    assert set(candidate_uid_fragments("u1:crm:ab", known_sources=["crm"])) == {
        "u1:crm:ab",
        "u1",
        "crm:ab",
        "u1:crm",
        "ab",
    }
    assert ":crm:u2" in candidate_uid_fragments(":crm:u2", known_sources=["crm"])
    assert "" not in candidate_uid_fragments("u1:crm:", known_sources=["crm"])
    assert candidate_uid_fragments("u1:crm:", known_sources=["crm"]) == ["u1:crm:", "u1", "crm:"]
    many_colons = ":".join(f"x{i}" for i in range(25))
    many_frags = candidate_uid_fragments(many_colons)
    assert ":".join(f"x{i}" for i in range(20)) in many_frags
    assert ":".join(f"x{i}" for i in range(21)) not in many_frags
    ord_frags = candidate_uid_fragments("ab:cd:1", known_sources=["ab", "ab:cd"])
    assert {"ab:cd:1", "1", "cd:1"} <= set(ord_frags)
    tail_frags = candidate_uid_fragments(f"{'x:' * 21}ab:cd:1", known_sources=["ab", "ab:cd"])
    assert tail_frags.index("1") < tail_frags.index("cd:1")

    assert is_known_source_prefix("crm", None) is False
    assert is_known_source_prefix("crm", []) is False
    assert is_known_source_prefix("src_crm", ["crm"]) is True
    assert split_anchor_source_uid("ab:1", ["a", "ab"]) == ("ab", "1")
    assert split_anchor_source_uid("src_a:1", ["a"]) == ("src_a", "1")
    assert split_anchor_source_uid("other:1", ["a"]) is None
    assert split_anchor_source_uid("nocolon", ["a"]) is None
    assert split_anchor_source_uid("a:", ["a"]) is None


def test_review_common_split_pair_id_known_pairs_and_fallbacks() -> None:
    """Verify split_pair_id triple-colon, known_pairs CI matching, bare-UID, and colon fallback branches."""
    from fused_engine.api.routers.review_common import split_pair_id

    assert split_pair_id("") is None
    assert split_pair_id("plain") is None
    assert split_pair_id("a:::u1:::b:::u2") == ("a", "u1", "b", "u2")
    assert split_pair_id(":::u1:::b:::u2") == (None, "u1", "b", "u2")
    assert split_pair_id("a:::u1:::b:::u2:::u3") == ("a", "u1", "b", "u2:::u3")
    assert split_pair_id("a:::u1:::b") is None
    assert split_pair_id("a::::::u2") is None

    kp_ci: set[tuple[str | None, str, str | None, str]] = {
        ("src_a", "u1:x", "src_b", "u2"),
        ("default", "b1", "crm", "b2"),
    }
    kp_single: set[tuple[str | None, str, str | None, str]] = {("src_a", "u1:x", "src_b", "u2")}
    assert split_pair_id("SRC_A:u1:x:SRC_B:u2", known_pairs=kp_ci) == ("src_a", "u1:x", "src_b", "u2")
    assert split_pair_id("SRC_A:u1:x:SRC_B:u3", known_pairs=kp_single) == ("SRC_A", "u1", "x", "SRC_B:u3")
    assert split_pair_id("SRC_A:u9:x:SRC_B:u2", known_pairs=kp_single) == ("SRC_A", "u9", "x", "SRC_B:u2")
    assert split_pair_id("SRC_X:u1:x:SRC_B:u2", known_pairs=kp_single) == ("SRC_X", "u1", "x", "SRC_B:u2")
    assert split_pair_id("SRC_A:u1:x:SRC_X:u2", known_pairs=kp_single) == ("SRC_A", "u1", "x", "SRC_X:u2")
    assert split_pair_id("b1:b2", known_pairs=kp_ci) == (None, "b1", "crm", "b2")
    assert split_pair_id("x:y", known_pairs=kp_ci) == (None, "x", None, "y")

    assert (
        split_pair_id("a::b:1", known_sources=["a", "b"]) == ("a", ":b", None, "1")
        or split_pair_id("a::b:1", known_sources=["a", "b"]) is not None
    )
    assert split_pair_id("a:1:b:", known_sources=["a", "b"]) is not None
    assert split_pair_id("ab:1:ab:2", known_sources=["a", "ab"]) == ("ab", "1", "ab", "2")
    assert split_pair_id("a:1:a:2:b:3", known_sources=["a", "b"], known_uids={"1", "1:a:2", "3"}) == (
        "a",
        "1:a:2",
        "b",
        "3",
    )
    assert split_pair_id("a:a:1:b:b:2", known_sources=["a", "b"], known_uids={"1", "2"}) == ("a", "1", "b", "2")
    assert split_pair_id("a:b:c:d", known_uids={"a:b", "c:d"}) == (None, "a:b", None, "c:d")
    assert split_pair_id(":a:b", known_uids={"", "a:b", "b"}) == (None, ":a", None, "b")
    assert split_pair_id("1:a:", known_uids={"1:a", ""}) == (None, "1", None, "a:")

    assert split_pair_id("a:1:2", known_sources={"a"}, known_uids={"1:2"}) is None
    assert split_pair_id("a:1:2", known_sources={"a"}, known_uids={"1"}) == (None, "a:1", None, "2")
    assert split_pair_id("u1:u2") == (None, "u1", None, "u2")
    assert split_pair_id("a:b:c:d:e:f", single_source=True) == (None, "a:b:c", None, "d:e:f")
    assert split_pair_id("123:ab:cd") == (None, "123", None, "ab:cd")
    assert split_pair_id("123:ab:456") == (None, "123:ab", None, "456")
    assert split_pair_id("123:456:ab:789:ef", single_source=True) == (None, "123", None, "456:ab:789:ef")
    assert split_pair_id("²:ab:cd", single_source=True) == (None, "²:ab", None, "cd")
    assert split_pair_id("123:ab:²", single_source=True) == (None, "123", None, "ab:²")
    assert split_pair_id("p0:p1:p2:p3:p4") == ("p0", "p1", "p2", "p3:p4")


def test_review_common_candidate_pairs_and_query_matching_uids(
    temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify load_round_candidate_pairs and query_matching_uids guard branches and schema resolution."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.api.routers.review_common import load_round_candidate_pairs, query_matching_uids
    from fused_engine.storage.store import ProjectStore as RuntimeProjectStore

    con = temp_project_store.get_duckdb_connection()
    assert load_round_candidate_pairs(None, temp_project_store, "r1") == set()
    assert load_round_candidate_pairs(con, temp_project_store, None) == set()
    assert load_round_candidate_pairs(con, temp_project_store, "missing") == set()

    with RuntimeProjectStore(":memory:", in_memory=True) as mem_store:
        mem_store.initialize_layout("MemPairs")
        assert load_round_candidate_pairs(con, mem_store, "r1") == set()

    rdir = temp_project_store.project_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    bad_pq = rdir / "round_bad_candidates.parquet"
    bad_pq.write_bytes(b"not_parquet")
    assert load_round_candidate_pairs(con, temp_project_store, "bad") == set()

    good_pq = rdir / "round_good_candidates.parquet"
    pq.write_table(
        pa.table(
            {
                "src_l": [None, "a", ""],
                "custom_l": ["u1", "u3", "u5"],
                "src_r": [None, None, ""],
                "custom_r": ["u2", "u4", "u6"],
            }
        ),
        good_pq,
    )
    loaded = load_round_candidate_pairs(con, temp_project_store, "good", preferred_uid="custom")
    assert (None, "u1", None, "u2") in loaded
    assert (None, "u2", None, "u1") in loaded
    assert (None, "u5", None, "u6") in loaded
    assert ("a", "u3", "default", "u4") in loaded
    assert (None, "u3", None, "u4") not in loaded

    con.execute(
        "CREATE TABLE q_tbl (custom_pk VARCHAR, name VARCHAR); INSERT INTO q_tbl VALUES ('k1', 'Ada'), (NULL, 'Null')"
    )
    assert query_matching_uids(con, {}, ["k1"]) == set()
    assert query_matching_uids(con, {"s": "q_tbl"}, []) == set()
    assert query_matching_uids(
        con, {"s": "q_tbl"}, ["k1", "missing"], cfg={"sources": [{"name": "s", "unique_id_col": "custom_pk"}]}
    ) == {"k1"}


def test_review_common_uid_sort_counts_stages_and_record_lookup(temp_project_store: ProjectStore) -> None:
    """Verify uid_sort_key, round_labeled_counts, invalidate_label_stages, resolve_source_pk_map, and lookup_hydrated_record."""
    from fused_engine.api.routers.review_common import (
        invalidate_label_stages,
        lookup_hydrated_record,
        resolve_source_pk_map,
        round_labeled_counts,
        round_to_response,
        uid_sort_key,
    )
    from fused_engine.storage.models import Meta

    assert uid_sort_key("-5") == (0, -5)
    assert uid_sort_key("12") == (0, 12)
    assert uid_sort_key("-abc") == (1, "-abc")
    assert uid_sort_key("12x") == (1, "12x")

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_crm (pk_crm VARCHAR, fn VARCHAR); INSERT INTO src_crm VALUES ('1', 'Ada')")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [
                {
                    "name": "CRM",
                    "alias": "legacy_crm",
                    "unique_id_col": "raw_pk",
                    "columns": ["raw_pk", "fn"],
                    "mapping": {"raw_pk": "pk_crm"},
                }
            ],
        }
    )

    with temp_project_store.get_sqlite_session() as s:
        assert round_labeled_counts(s, [], store=temp_project_store) == {}
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add(LabelSet(id="ls_rc", name="RC", kind="human"))
        s.flush()
        rr = ReviewRound(id="rr_rc", label_set_id="ls_rc", model_in_version="v1", status="in_progress")
        s.add(rr)
        s.flush()
        s.add_all(
            [
                Label(
                    id="l_rc1",
                    label_set_id="ls_rc",
                    round_id="rr_rc",
                    uid_l="10",
                    src_l="",
                    uid_r="2",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="al",
                ),
                Label(
                    id="l_rc2",
                    label_set_id="ls_rc",
                    round_id="rr_rc",
                    uid_l="2",
                    src_l="crm",
                    uid_r="10",
                    src_r="src_crm",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="al",
                ),
            ]
        )
        s.commit()
        assert round_labeled_counts(s, ["rr_rc"], store=temp_project_store) == {"rr_rc": 1}
        assert round_labeled_counts(s, ["rr_rc"], store=None) == {"rr_rc": 2}
        assert round_to_response(rr, labeled_count=1).current_index == 0

        meta = s.get(Meta, 1)
        assert meta is not None
        s.delete(meta)
        s.commit()
        invalidate_label_stages(s, "no meta")

    pk_map = resolve_source_pk_map(
        con, {"crm": "src_crm", "unlisted": "src_crm", "": "src_crm"}, temp_project_store.read_config()
    )
    assert pk_map["crm"] == "pk_crm"
    assert pk_map["norm_crm"] == "pk_crm"

    recs_ci = {("norm_crm", "1"): {"PK_CRM": "99", "fn": "Ada"}}
    rec_fix = lookup_hydrated_record("1", "SRC_CRM", {}, recs_ci, {}, pk_map, "pk_crm", "unique_id", 1)
    assert rec_fix == {"fn": "Ada", "pk_crm": "1"}
    rec_def = lookup_hydrated_record(
        "1", "default", {}, recs_ci, {"1": {"pk_crm": "1", "fn": "Def"}}, pk_map, "pk_crm", "unique_id", 1
    )
    assert rec_def == {"pk_crm": "1", "fn": "Def"}
    rec_ms = lookup_hydrated_record("2", None, {}, recs_ci, {}, pk_map, "pk_crm", "unique_id", 2)
    assert rec_ms == {"unique_id": "2", "pk_crm": "2"}


def test_review_tickets_expiry_candidates_and_bridge_hydration_branches(temp_project_store: ProjectStore) -> None:
    """Verify ticket expiry cleanup, candidate parquet discovery, and bridge hydration edge branches."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.review_tickets as rt_mod
    import fused_engine.api.routers.review_tickets.candidates as cand_mod
    import fused_engine.api.routers.review_tickets.hydration as hyd_mod

    ts = rt_mod.TicketStore(max_capacity=5)
    t_exp, _ = ts.issue_ticket_with_nonce("1:2", ttl_seconds=-1.0)
    ts.issue_ticket_with_nonce("3:4", ttl_seconds=60.0)
    assert ts.validate_and_consume(t_exp) is None
    assert rt_mod._is_holdout_round_id(temp_project_store, "missing_rr") is False

    con = temp_project_store.get_duckdb_connection()
    assert cand_mod._load_candidate_comparisons(con, temp_project_store, {}, []) == []
    assert hyd_mod._load_bridge_ticket_item(temp_project_store, "missing", "") is None
    assert hyd_mod._bridge_fallback_record_id(None) == ""
    assert hyd_mod._collect_tool_wide_recs(temp_project_store, {}, {}, {}, "", None) == []
    assert hyd_mod._synthesize_bridge_cluster_pairs(con, {}, "a", "1", ["c1"], {}, None) == []
    assert hyd_mod._hydrate_and_score_wide(
        con, temp_project_store, {}, {}, [{"unique_id_l": "1", "unique_id_r": "2"}]
    ) == [{"unique_id_l": "1", "unique_id_r": "2"}]

    rdir = temp_project_store.project_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}),
        rdir / "round_any_candidates.parquet",
    )
    assert len(cand_mod._candidate_parquet_files(temp_project_store, None)) == 1

    con.execute("CREATE TABLE src_b (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_b VALUES ('2', 'Bob')")
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'a:1'), ('c1', 'b:2')"
    )
    cfg: dict[str, Any] = {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}
    assert "b" in cand_mod._resolve_all_review_tables(con, cfg, include_all_sources=True)
    syn = hyd_mod._synthesize_bridge_cluster_pairs(con, cfg, "a", "a:1", ["c1"], {"c1": 2.0}, None)
    assert len(syn) == 1
    assert syn[0]["unique_id_r"] == "2"
    assert (
        cand_mod._matches_anchor_side(
            {"unique_id_l": "9", "unique_id_r": "8", "source_dataset_l": "a", "source_dataset_r": "b"}, "a", "1"
        )
        is False
    )


def test_review_common_uid_sort_holdout_response_and_stage_guards(temp_project_store: ProjectStore) -> None:
    """Verify uid_sort_key ASCII guard, is_holdout_round, round_to_response kw-only/defaults, and stage invalidation."""
    from types import SimpleNamespace

    from fused_engine.api.routers.review_common import (
        invalidate_label_stages,
        is_holdout_round,
        round_to_response,
        uid_sort_key,
    )
    from fused_engine.storage.models import Meta

    assert uid_sort_key("-²1") == (1, "-²1")

    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add(LabelSet(id="ls_ho_g", name="HOG", kind="human"))
        s.flush()
        ho_kind = "holdout_" + "4band"
        rr_ho = ReviewRound(
            id="rr_ho",
            label_set_id="ls_ho_g",
            model_in_version="v1",
            status="in_progress",
            metrics_delta_json={"kind": ho_kind},
        )
        rr_a = ReviewRound(
            id="rr_a",
            label_set_id="ls_ho_g",
            model_in_version="v1",
            status="in_progress",
            metrics_delta_json={"kind": "a_band"},
        )
        rr_z = ReviewRound(
            id="rr_z",
            label_set_id="ls_ho_g",
            model_in_version="v1",
            status="in_progress",
            metrics_delta_json={"kind": "z_band"},
        )
        s.add_all([rr_ho, rr_a, rr_z])
        s.commit()

        assert is_holdout_round(rr_ho) is True
        assert is_holdout_round(rr_a) is False
        assert is_holdout_round(rr_z) is False

        with pytest.raises(TypeError):
            round_to_response(rr_a, 1)  # type: ignore[call-arg]

        assert round_to_response(rr_ho).label_set_kind == "holdout"
        assert round_to_response(rr_a).label_set_kind is None
        assert round_to_response(rr_a, label_set_kind="human").label_set_kind == "human"

        ns = SimpleNamespace(
            id="rr_ns",
            label_set_id="ls_ho_g",
            model_in_version="v1",
            model_out_version=None,
            status="in_progress",
            record_ids_json=[],
            pool_pair_flips=None,
            pool_flip_rate=None,
            started_at=rr_a.started_at,
            finished_at=None,
            metrics_delta_json=None,
        )
        assert round_to_response(ns).current_index == 0  # type: ignore[arg-type]

        meta = s.get(Meta, 1)
        assert meta is not None
        meta.stage_state_json = {"training": {"status": "aborted"}, "export": {"status": "done"}}
        s.commit()
        invalidate_label_stages(s, "labels changed")
        s.commit()
        s.refresh(meta)
        assert meta.stage_state_json["training"]["status"] == "aborted"
        assert meta.stage_state_json["export"]["status"] == "stale"


def test_review_common_round_labeled_counts_source_and_link_mode_edges(temp_project_store: ProjectStore) -> None:
    """Verify round_labeled_counts single/multi-source link modes and default-source canonicalization boundaries."""
    from fused_engine.api.routers.review_common import round_labeled_counts

    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add(LabelSet(id="ls_cnt", name="Cnt", kind="human"))
        s.flush()
        s.add_all(
            [
                ReviewRound(id="rr_1", label_set_id="ls_cnt", model_in_version="v1", status="in_progress"),
                ReviewRound(id="rr_2", label_set_id="ls_cnt", model_in_version="v1", status="in_progress"),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    id="lc1",
                    label_set_id="ls_cnt",
                    round_id="rr_1",
                    uid_l="1",
                    src_l=" DEFAULT ",
                    uid_r="2",
                    src_r=" DEFAULT ",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="al",
                ),
                Label(
                    id="lc2",
                    label_set_id="ls_cnt",
                    round_id="rr_1",
                    uid_l="1",
                    src_l="mid_src",
                    uid_r="2",
                    src_r="mid_src",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="al",
                ),
                Label(
                    id="lc3",
                    label_set_id="ls_cnt",
                    round_id="rr_2",
                    uid_l="1",
                    src_l="a_src",
                    uid_r="2",
                    src_r="mid_src",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="al",
                ),
                Label(
                    id="lc4",
                    label_set_id="ls_cnt",
                    round_id="rr_2",
                    uid_l="1",
                    src_l="z_src",
                    uid_r="2",
                    src_r="mid_src",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="al",
                ),
                Label(
                    id="lc5",
                    label_set_id="ls_cnt",
                    round_id="rr_2",
                    uid_l="1",
                    src_l="mid_src",
                    uid_r="2",
                    src_r="a_src",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="al",
                ),
                Label(
                    id="lc6",
                    label_set_id="ls_cnt",
                    round_id="rr_2",
                    uid_l="1",
                    src_l="mid_src",
                    uid_r="2",
                    src_r="z_src",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="al",
                ),
                Label(
                    id="lc7",
                    label_set_id="ls_cnt",
                    round_id="rr_2",
                    uid_l="1",
                    src_l="mid_src",
                    uid_r="2",
                    src_r="mid_src",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

        cfg_single = {**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "mid_src"}]}
        temp_project_store.write_config(cfg_single)
        assert round_labeled_counts(s, ["rr_1", "rr_2"], store=temp_project_store) == {"rr_1": 1, "rr_2": 5}

        cfg_two_dedupe = {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "mid_src"}, {"name": "other_src"}],
        }
        temp_project_store.write_config(cfg_two_dedupe)
        assert round_labeled_counts(s, ["rr_1"], store=temp_project_store) == {"rr_1": 2}


def test_review_common_resolve_pk_map_and_lookup_hydrated_edges(temp_project_store: ProjectStore) -> None:
    """Verify resolve_source_pk_map and lookup_hydrated_record cover alias mappings, top_ucol, and coercion edges."""
    from fused_engine.api.routers.review_common import lookup_hydrated_record, resolve_source_pk_map

    con = temp_project_store.get_duckdb_connection()
    con.execute('CREATE TABLE src_crm (__row BIGINT, "PK_CRM" VARCHAR, fn VARCHAR)')
    con.execute("CREATE TABLE src_top (__row BIGINT, top_pk VARCHAR, fn VARCHAR)")
    con.execute("CREATE TABLE src_def (unique_id VARCHAR, fn VARCHAR)")

    cfg_alias: dict[str, Any] = {
        "sources": [
            {"name": "crm", "alias": "legacy_crm", "unique_id_col": "raw_pk", "mapping": {"raw_pk": "pk_crm"}},
            {"name": "top", "columns": ["top_pk", "fn"]},
        ],
        "unique_id_column_name": "top_pk",
    }
    pk_map = resolve_source_pk_map(con, {"legacy_crm": "src_crm", "top": "src_top", "def": "src_def"}, cfg_alias)
    assert pk_map["legacy_crm"] == "PK_CRM"
    assert pk_map["top"] == "top_pk"
    assert pk_map["def"] == "unique_id"

    by_key = {("alpha", "1"): {"m_id": "1", "tag": "alpha"}}
    by_uid: dict[str, dict[str, Any]] = {"1": {"m_id": "1", "tag": "uid"}, "12": {"m_id": 12}}
    assert lookup_hydrated_record("1", "alpha", by_key, {}, by_uid, {}, "m_id", "unique_id", 2)["tag"] == "alpha"
    assert (
        lookup_hydrated_record(
            "1", "DEFAULT", {("default", "1"): {"m_id": "1", "tag": "bad"}}, {}, by_uid, {}, "m_id", "unique_id", 2
        )["tag"]
        == "uid"
    )

    for pks in ({"SRC_CRM": "pk_x"}, {"CRM": "pk_x"}, {"src_crm": "pk_x"}, {"crm": "pk_x"}):
        res = lookup_hydrated_record("12", "SRC_CRM", {}, {}, by_uid, pks, "m_id", "unique_id", 2)
        assert res["m_id"] == "12"
        assert type(res["m_id"]) is str

    assert (
        type(lookup_hydrated_record("12", None, {}, {}, by_uid, {"only": "pk_x"}, "m_id", "unique_id", 0)["m_id"])
        is int
    )
    assert (
        type(lookup_hydrated_record("12", None, {}, {}, by_uid, {"only": "pk_x"}, "m_id", "unique_id", 1)["m_id"])
        is str
    )
    assert (
        type(lookup_hydrated_record("12", None, {}, {}, by_uid, {"only": "pk_x"}, "m_id", "unique_id", 2)["m_id"])
        is int
    )

    same_pk = "m_" + "id"
    same_uid = "1" + "2"
    assert (
        type(
            lookup_hydrated_record(
                same_uid, None, {}, {}, {"12": {"m_id": 12}}, {"o": same_pk}, "m_id", "unique_id", 1
            )["m_id"]
        )
        is int
    )
    assert (
        type(
            lookup_hydrated_record("12", None, {}, {}, {"12": {"m_id": 12}}, {"o": "a_pk"}, "m_id", "unique_id", 1)[
                "m_id"
            ]
        )
        is str
    )
    assert (
        type(
            lookup_hydrated_record("12", None, {}, {}, {"12": {"m_id": 12}}, {"o": "z_pk"}, "m_id", "unique_id", 1)[
                "m_id"
            ]
        )
        is str
    )
    assert (
        lookup_hydrated_record("12", None, {}, {}, {"12": {"m_id": None}}, {"o": "m_id"}, "m_id", "unique_id", 1)[
            "m_id"
        ]
        == "12"
    )
    assert (
        lookup_hydrated_record("m", None, {}, {}, {"m": {"m_id": "a"}}, {"o": "m_id"}, "m_id", "unique_id", 1)["m_id"]
        == "m"
    )
    assert (
        lookup_hydrated_record("m", None, {}, {}, {"m": {"m_id": "z"}}, {"o": "m_id"}, "m_id", "unique_id", 1)["m_id"]
        == "m"
    )


def test_review_common_pair_ids_candidate_and_prefix_boundaries(temp_project_store: ProjectStore) -> None:
    """Verify strip_redundant_src_prefix, candidate_uid_fragments, load_round_candidate_pairs, and anchor splitting."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.api.routers.review_common import (
        candidate_uid_fragments,
        load_round_candidate_pairs,
        query_matching_uids,
        split_anchor_source_uid,
        strip_redundant_src_prefix,
    )

    assert strip_redundant_src_prefix("default", "default:1") == "default:1"
    assert split_anchor_source_uid("a:b:1", ["a", "a:b"]) == ("a:b", "1")

    long_pfx = "a:" * 22
    assert "2" in candidate_uid_fragments(f"{long_pfx}1:sb:2", known_sources=["sb"])
    assert f"{long_pfx}1" not in candidate_uid_fragments(f"{long_pfx}1:sb:", known_sources=["sb"])

    con = temp_project_store.get_duckdb_connection()
    with pytest.raises(TypeError):
        load_round_candidate_pairs(con, temp_project_store, "r1", "uid")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        query_matching_uids(con, {}, [], None)  # type: ignore[call-arg]

    rdir = temp_project_store.project_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "src_l": ["default", "z_src", "default", "a_src"],
                "unique_id_l": ["u1", "u3", "u5", "u7"],
                "src_r": ["a_src", "default", "z_src", "b_src"],
                "unique_id_r": ["u2", "u4", "u6", "u8"],
            }
        ),
        rdir / "round_mix_src_candidates.parquet",
    )
    loaded = load_round_candidate_pairs(con, temp_project_store, "mix_src")
    assert ("default", "u1", "a_src", "u2") in loaded
    assert (None, "u1", None, "u2") not in loaded
    assert (None, "u3", None, "u4") not in loaded
    assert (None, "u5", None, "u6") not in loaded

    pq.write_table(pa.table({"unique_id_l": ["x1"], "unique_id_r": ["x2"]}), rdir / "round_nosrc_candidates.parquet")
    loaded_nosrc = load_round_candidate_pairs(con, temp_project_store, "nosrc")
    assert (None, "x1", None, "x2") in loaded_nosrc


def test_review_common_split_pair_id_mutation_boundaries() -> None:
    """Verify split_pair_id known_pairs length/slices, triple-colon guards, candidate UID precedence, and bare colons."""
    from fused_engine.api.routers.review_common import split_pair_id

    with pytest.raises(TypeError):
        split_pair_id("1:2", None)  # type: ignore[call-arg]

    assert split_pair_id("a::b:1", known_sources=["a", "b"], single_source=True) == (None, "a:", None, "b:1")
    assert split_pair_id("src_a:::1:::src_b:::") is None
    assert split_pair_id("src_a::::::src_b:::2") is None
    assert split_pair_id(":::1::::::2") == (None, "1", None, "2")

    kp_odd: set[tuple[str | None, str, str | None, str]] = {("sa", "1:23", "sb", "4:5"), ("sa", "1:23", "sb", "4:5:6")}
    assert split_pair_id("SA:1:23:SB:4:5", known_pairs=kp_odd) == ("sa", "1:23", "sb", "4:5")
    assert split_pair_id("SA:1:23:SB:4:5", known_sources={"SA", "SB"}, known_pairs={(None, "1:23", "sb", "4:5")}) == (
        "SA",
        "1:23",
        "SB",
        "4:5",
    )
    bad_kps: tuple[set[tuple[str | None, str, str | None, str]], ...] = (
        {("zz", "1:23", "sb", "4:5")},
        {("sa", "9:99", "sb", "4:5")},
        {("sa", "1:23", "zz", "4:5")},
        {("sa", "1:23", "sb", "9:9")},
    )
    for bad_kp in bad_kps:
        assert split_pair_id("SA:1:23:SB:4:5", known_sources={"SA", "SB"}, known_pairs=bad_kp) == (
            "SA",
            "1:23",
            "SB",
            "4:5",
        )

    assert split_pair_id("1:2", known_pairs={("a_src", "1", "z_src", "2")}) == ("a_src", "1", "z_src", "2")
    assert split_pair_id("1:2", known_pairs={("z_src", "1", "a_src", "2")}) == ("z_src", "1", "a_src", "2")
    assert split_pair_id("1:2", known_pairs={("DEFAULT", "1", "DEFAULT", "2")}) == (None, "1", None, "2")

    assert split_pair_id("a:a:1:a:2", known_sources={"a"}, known_uids={"a:1", "1", "2"}) == ("a", "a:1", "a", "2")
    assert split_pair_id("a:a:1:a:2:a:a:3", known_sources={"a"}, known_uids={"1", "1:a:2", "3"}) == (
        "a",
        "1:a:2",
        "a",
        "3",
    )
    assert split_pair_id("12:34", known_uids={"1", ":34", "12", "34"}) == (None, "12", None, "34")
    assert split_pair_id("1a:34", known_uids={"1", ":34", "1a", "34"}) == (None, "1a", None, "34")
    assert split_pair_id("a:b:c", known_uids={"a", "b:c"}) == (None, "a", None, "b:c")
    assert split_pair_id("1:2:c", known_uids={"1:2", "c"}) == (None, "1:2", None, "c")
    assert split_pair_id("a:b:1:a:b:2", known_sources={"a", "a:b"}) == ("a:b", "1", "a:b", "2")
    assert split_pair_id("a:1:a:2:a:3", known_sources={"a"}) == ("a", "1", "a", "2:a:3")


@pytest.mark.asyncio
async def test_export_worksheet_csv_hydration_truth_exclusion_and_errors(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify worksheet CSV export hydrates features, excludes truth/internal cols, sanitizes formulas, and enforces 404/422."""
    from fused_engine.storage.models import Meta

    assert (await client.post("/api/v1/review/rounds/missing_ws/export-worksheet")).json()["code"] == "ROUND_NOT_FOUND"

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_alpha (unique_id VARCHAR, first_name VARCHAR, tf_fn DOUBLE, gamma_fn INT, secret_meta VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_alpha VALUES ('1', '=SUM(A1)', 0.5, 2, 'hide1', 'c1'), ('2', 'Bob', 0.2, 1, 'hide2', 'c1'); "
        "CREATE TABLE src_beta (unique_id VARCHAR, first_name VARCHAR, city VARCHAR, custom_truth VARCHAR); "
        "INSERT INTO src_beta VALUES ('10', 'AdaB', NULL, 't1')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_and_dedupe",
            "truth_col": "secret_meta",
            "sources": [
                {"name": "alpha", "unique_id_col": "unique_id", "truth_col": "__none__"},
                {"name": "beta", "unique_id_col": "unique_id", "truth_col": "custom_truth"},
            ],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        meta = s.get(Meta, 1)
        assert meta is not None
        meta.draft_config_json = {"truth_col": "cluster"}
        s.add(meta)
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add_all(
            [LabelSet(id="ls_ws_h", name="WsH", kind="human"), LabelSet(id="ls_ws_o", name="WsO", kind="holdout")]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ws_h",
                    label_set_id="ls_ws_h",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["unparseable", "alpha:1:alpha:2", "alpha:2:beta:10"],
                ),
                ReviewRound(
                    id="rr_ws_o",
                    label_set_id="ls_ws_o",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["alpha:::1:::alpha:::2"],
                    metrics_delta_json={"kind": "holdout_4band"},
                ),
            ]
        )
        s.flush()
        # Swapped endpoints (alpha:2, alpha:1) + unsure (None score) on second pair
        s.add_all(
            [
                Label(
                    id="l_ws1",
                    label_set_id="ls_ws_h",
                    round_id="rr_ws_h",
                    uid_l="2",
                    src_l="src_alpha",
                    uid_r="1",
                    src_r="src_alpha",
                    clerical_match_score=1.0,
                    note="verified",
                    reviewer="u",
                    queue_source="manual",
                ),
                Label(
                    id="l_ws2",
                    label_set_id="ls_ws_h",
                    round_id="rr_ws_h",
                    uid_l="10",
                    src_l="beta",
                    uid_r="2",
                    src_r="alpha",
                    clerical_match_score=None,
                    note=None,
                    reviewer="u",
                    queue_source="manual",
                ),
                Label(
                    id="l_wso",
                    label_set_id="ls_ws_o",
                    round_id="rr_ws_o",
                    uid_l="1",
                    src_l="alpha",
                    uid_r="2",
                    src_r="alpha",
                    clerical_match_score=0.0,
                    note="ho_note",
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        s.commit()

    csv_dest = tmp_path / "ws_out.csv"
    r_csv = await client.post(
        "/api/v1/review/rounds/rr_ws_h/export-worksheet", json={"destination_path": str(csv_dest)}
    )
    assert r_csv.status_code == 200
    body = r_csv.json()
    assert (body["status"], body["round_id"], body["format"], body["row_count"]) == ("exported", "rr_ws_h", "csv", 2)
    assert body["columns"] == [
        "source_dataset_l",
        "unique_id_l",
        "source_dataset_r",
        "unique_id_r",
        "first_name_l",
        "first_name_r",
        "city_l",
        "city_r",
        "clerical_match_score",
        "note",
    ]
    csv_txt = csv_dest.read_text(encoding="utf-8")
    assert "'=SUM(A1)" in csv_txt
    assert "verified" in csv_txt
    assert "secret_meta" not in csv_txt
    assert "custom_truth" not in csv_txt
    assert "tf_fn" not in csv_txt

    r_ho_csv = await client.post(
        "/api/v1/review/rounds/rr_ws_o/export-worksheet",
        json={"destination_path": str(tmp_path / "ho_ws.csv"), "format": "csv"},
    )
    assert r_ho_csv.status_code == 200
    assert "ho_note" in (tmp_path / "ho_ws.csv").read_text(encoding="utf-8")

    with patch("fused_engine.api.routers.review_oracle.worksheet.export_to_csv", side_effect=ValueError("bad write")):
        r_err = await client.post(
            "/api/v1/review/rounds/rr_ws_h/export-worksheet", json={"destination_path": str(csv_dest), "format": "csv"}
        )
    assert (r_err.status_code, r_err.json()["code"]) == (422, "INVALID_WORKSHEET_EXPORT")
    assert r_err.json()["remediation"]


@pytest.mark.asyncio
async def test_export_worksheet_default_xlsx_and_empty_round(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify worksheet export defaults to .xlsx when req is omitted and handles 0-row rounds cleanly."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_a VALUES ('1', 'Ada'), ('2', 'Ada')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}], "link_mode": "dedupe_only"}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add(LabelSet(id="ls_xlsx", name="XlsxSet", kind="human"))
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr/xlsx:1",
                    label_set_id="ls_xlsx",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["1:2"],
                ),
                ReviewRound(
                    id="rr_empty_ws",
                    label_set_id="ls_xlsx",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=[],
                ),
            ]
        )
        s.commit()

    r_xlsx = await client.post("/api/v1/review/rounds/rr_empty_ws/export-worksheet")
    assert r_xlsx.status_code == 200
    bx = r_xlsx.json()
    assert (bx["format"], bx["row_count"]) == ("xlsx", 0)
    assert bx["path"].endswith("holdout_worksheet_rr_empty_ws.xlsx")

    from pathlib import Path as RuntimePath

    assert RuntimePath(bx["path"]).is_file()
    assert RuntimePath(bx["path"]).stat().st_size > 0

    r_empty_csv = await client.post(
        "/api/v1/review/rounds/rr_empty_ws/export-worksheet",
        json={"destination_path": str(tmp_path / "empty.csv"), "format": "csv"},
    )
    assert (r_empty_csv.status_code, r_empty_csv.json()["row_count"]) == (200, 0)


@pytest.mark.asyncio
async def test_auto_label_oracle_errors_candidate_parquet_and_unlabeled_truth(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify auto-label 404/400/422 guards, candidate parquet known_pairs lookup, meta truth_col fallback, and empty-anchor skips."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.storage.models import Meta

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ent (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_ent VALUES ('2', 'Ada', 'c1'), ('10', 'Ada2', 'c1'), ('20', 'Bob', 'c2')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR); "
        "INSERT INTO scored_pairs VALUES ('2', '20')"
    )
    # Configured source name with 'src_' prefix triggers cs != src_name in truth lookup; link_mode omitted (eff_lt=None)
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "src_ent"}]})
    rdir = temp_project_store.project_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": ["10"], "unique_id_r": ["2"]}), rdir / "round_rr_ora_ok_candidates.parquet")

    with temp_project_store.get_sqlite_session() as s:
        meta = s.get(Meta, 1)
        assert meta is not None
        meta.draft_config_json = {"truth_col": "nonexistent_truth_col"}
        s.add(meta)
        s.add_all(
            [
                LabelSet(id="ls_ora_e", name="OraE", kind="simulation"),
                ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ora_ok",
                    label_set_id="ls_ora_e",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["", "10:2", "2:10", "2:2", "999:10", "20", "20"],
                ),
                ReviewRound(
                    id="rr_ora_nomatch",
                    label_set_id="ls_ora_e",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["999:888"],
                ),
                ReviewRound(
                    id="rr_ora_aborted",
                    label_set_id="ls_ora_e",
                    model_in_version="v1",
                    status="aborted",
                    record_ids_json=["10:2"],
                ),
            ]
        )
        s.flush()
        # Pre-existing label for (2, 10) ensures seen_pairs deduplicates and canon_pair_key swaps ('10' vs '2')
        s.add(
            Label(
                id="l_seen_ora",
                label_set_id="ls_ora_e",
                round_id="rr_ora_ok",
                uid_l="10",
                src_l="default",
                uid_r="2",
                src_r="default",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="manual",
            )
        )
        s.commit()

    assert (await client.post("/api/v1/review/rounds/missing_ora/auto-label")).json()["code"] == "ROUND_NOT_FOUND"
    assert (await client.post("/api/v1/review/rounds/rr_ora_aborted/auto-label")).json()[
        "code"
    ] == "INVALID_ROUND_STATE"
    assert (await client.post("/api/v1/review/rounds/rr_ora_nomatch/auto-label")).json()[
        "code"
    ] == "NO_TRUTH_LABELS_MATCHED"

    with patch(
        "fused_engine.api.routers.review.verify_truth_cluster_cardinality",
        side_effect=ValueError("TRUTH_CLUSTER_EXPLOSION too big"),
    ):
        r_exp = await client.post("/api/v1/review/rounds/rr_ora_ok/auto-label")
        assert (r_exp.status_code, r_exp.json()["code"]) == (422, "TRUTH_CLUSTER_EXPLOSION")

    with patch("fused_engine.api.routers.review.verify_truth_cluster_cardinality", side_effect=ValueError("bad truth")):
        r_inv = await client.post("/api/v1/review/rounds/rr_ora_ok/auto-label")
        assert (r_inv.status_code, r_inv.json()["code"]) == (400, "INVALID_ORACLE")

    r_ok = await client.post("/api/v1/review/rounds/rr_ora_ok/auto-label")
    assert r_ok.status_code == 200
    assert (r_ok.json()["status"], r_ok.json()["labeled_count"], r_ok.json()["label_set_kind"]) == (
        "ready_to_retrain",
        2,
        "simulation",
    )

    with temp_project_store.get_sqlite_session() as s:
        lbls = list(s.query(Label).filter(Label.round_id == "rr_ora_ok").all())
        assert len(lbls) == 2
        added = next(lbl for lbl in lbls if lbl.id != "l_seen_ora")
        assert (added.uid_l, added.uid_r, added.clerical_match_score, added.reviewer) == (
            "2",
            "20",
            0.0,
            "simulation_oracle",
        )


@pytest.mark.asyncio
async def test_auto_label_without_scored_pairs_and_missing_truth_column(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify auto-label handles absent scored_pairs and raises MISSING_TRUTH_COLUMN when truth_col is __none__."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ent (unique_id VARCHAR, fn VARCHAR, cluster VARCHAR); INSERT INTO src_ent VALUES ('1', 'Ada', 'c1')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "ent", "unique_id_col": "unique_id", "truth_col": "cluster"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_nosp", name="NoSP", kind="simulation"))
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_nosp", label_set_id="ls_nosp", model_in_version="v1", status="in_progress", record_ids_json=["1"]
            )
        )
        s.commit()

    r_nosp = await client.post("/api/v1/review/rounds/rr_nosp/auto-label")
    assert r_nosp.status_code == 200
    assert (r_nosp.json()["status"], r_nosp.json()["labeled_count"]) == ("ready_to_retrain", 0)

    temp_project_store.update_config(
        lambda cfg: cfg.update({"sources": [{"name": "ent", "unique_id_col": "unique_id", "truth_col": "__none__"}]})
    )
    with temp_project_store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, "rr_nosp")
        assert rr is not None
        rr.status = "in_progress"
        s.commit()
    r_miss = await client.post("/api/v1/review/rounds/rr_nosp/auto-label")
    assert (r_miss.status_code, r_miss.json()["code"]) == (400, "MISSING_TRUTH_COLUMN")
    assert r_miss.json()["remediation"]

    # Empty-anchor-only round and single-source 'default' fallback lookup_truth
    con.execute(
        "DROP TABLE src_ent; CREATE TABLE src_default (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_default VALUES ('1', 'c1')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "default", "unique_id_col": "unique_id", "truth_col": "cluster"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ReviewRound(
                id="rr_empty_anc",
                label_set_id="ls_nosp",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=[""],
            )
        )
        s.add(
            ReviewRound(
                id="rr_def_fb",
                label_set_id="ls_nosp",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=["default:1:default:999"],
            )
        )
        s.commit()
    r_ea = await client.post("/api/v1/review/rounds/rr_empty_anc/auto-label")
    assert (r_ea.status_code, r_ea.json()["code"]) == (422, "NO_TRUTH_LABELS_MATCHED")
    r_df = await client.post("/api/v1/review/rounds/rr_def_fb/auto-label")
    assert (r_df.status_code, r_df.json()["status"], r_df.json()["labeled_count"]) == (200, "ready_to_retrain", 0)


@pytest.mark.asyncio
async def test_auto_label_lock_retry_missing_labelset_and_existing_no_truth(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, temp_project_store: ProjectStore
) -> None:
    """Verify auto-label retries transient SQLite locks, tolerates missing LabelSet, and allows pre-labeled no-truth rounds."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ent (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_ent VALUES ('1', 'c1'), ('2', 'c1')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "ent"}], "link_mode": "dedupe_only"}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_rt", name="Rt", kind="simulation"),
                ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_rt",
                    label_set_id="ls_rt",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["1:2"],
                ),
                ReviewRound(
                    id="rr_nol",
                    label_set_id="ls_rt",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["999:888"],
                ),
            ]
        )
        s.flush()
        s.add(
            Label(
                id="l_nol",
                label_set_id="ls_rt",
                round_id="rr_nol",
                uid_l="1",
                src_l="ent",
                uid_r="2",
                src_r="ent",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="manual",
            )
        )
        s.commit()

    orig_commit = Session.commit
    attempts = {"n": 0}

    def _flaky_commit(self: Session) -> None:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise OperationalError("COMMIT", {}, sqlite3.OperationalError("database is locked"))
        orig_commit(self)

    with monkeypatch.context() as mp:
        mp.setattr("tenacity.nap.time.sleep", lambda _secs: None)
        mp.setattr(Session, "commit", _flaky_commit)
        r_rt = await client.post("/api/v1/review/rounds/rr_rt/auto-label")
    assert (r_rt.status_code, attempts["n"] >= 2) == (200, True)

    orig_get = Session.get

    def _missing_ls(self: Session, entity: Any, ident: Any, *args: Any, **kwargs: Any) -> Any:
        return None if entity is LabelSet else orig_get(self, entity, ident, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Session, "get", _missing_ls)
        r_nol = await client.post("/api/v1/review/rounds/rr_nol/auto-label")
    assert (r_nol.status_code, r_nol.json()["labeled_count"], r_nol.json()["label_set_kind"]) == (200, 1, None)


@pytest.mark.asyncio
async def test_export_worksheet_retry_holdout_meta_truth_and_real_xlsx(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify worksheet lock retry, holdout-only round filtering, meta truth exclusion, string Arrow col, and real XLSX bytes."""
    import csv
    import io
    from pathlib import Path as RuntimePath

    from fused_engine.storage.models import Meta

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_alpha (unique_id VARCHAR, City VARCHAR, Meta_Secret VARCHAR, Top_Secret VARCHAR); "
        "INSERT INTO src_alpha VALUES ('1', 'Boston', 'ms1', 'ts1'), ('2', 'Paris', 'ms2', 'ts2'); "
        "CREATE TABLE src_beta (unique_id VARCHAR, City VARCHAR); "
        "INSERT INTO src_beta VALUES ('10', NULL), ('20', NULL)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_and_dedupe",
            "truth_col": "Top_Secret",
            "sources": [{"name": "alpha"}, {"name": "beta"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        meta = s.get(Meta, 1)
        assert meta is not None
        meta.draft_config_json = {"truth_col": "Meta_Secret"}
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add(LabelSet(id="ls_ho_clean", name="HoClean", kind="holdout"))
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ho_other",
                    label_set_id="ls_ho_clean",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["alpha:1:beta:20"],
                ),
                ReviewRound(
                    id="rr_ho_target_123456789012345",
                    label_set_id="ls_ho_clean",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["beta:10:alpha:2", "alpha:1:beta:20"],
                ),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    id="l_ho_other",
                    label_set_id="ls_ho_clean",
                    round_id="rr_ho_other",
                    uid_l="1",
                    src_l="alpha",
                    uid_r="20",
                    src_r="beta",
                    clerical_match_score=0.0,
                    note="leak_other_round",
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    id="l_ho_target",
                    label_set_id="ls_ho_clean",
                    round_id="rr_ho_target_123456789012345",
                    uid_l="2",
                    src_l="alpha",
                    uid_r="10",
                    src_r="beta",
                    clerical_match_score=1.0,
                    note="verified_swap",
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        s.commit()

    orig_exec = Session.execute
    calls = {"n": 0}

    def _flaky_exec(self: Session, stmt: Any, *args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OperationalError("SELECT", {}, sqlite3.OperationalError("database is locked"))
        return orig_exec(self, stmt, *args, **kwargs)

    csv_dest = tmp_path / "ws_meta.csv"
    with monkeypatch.context() as mp:
        mp.setattr("tenacity.nap.time.sleep", lambda _secs: None)
        mp.setattr(Session, "execute", _flaky_exec)
        r_csv = await client.post(
            "/api/v1/review/rounds/rr_ho_target_123456789012345/export-worksheet",
            json={"destination_path": str(csv_dest), "format": "csv"},
        )
    assert (r_csv.status_code, calls["n"] >= 2) == (200, True)
    cols = r_csv.json()["columns"]
    assert "Meta_Secret_l" not in cols
    assert "Top_Secret_l" not in cols
    rows = list(csv.DictReader(io.StringIO(csv_dest.read_text(encoding="utf-8"))))
    assert len(rows) == 2
    assert (rows[0]["City_l"], rows[0]["City_r"], rows[0]["note"]) == ("", "Paris", "verified_swap")
    assert (rows[1]["City_l"], rows[1]["note"]) == ("Boston", "")

    r_xlsx = await client.post("/api/v1/review/rounds/rr_ho_target_123456789012345/export-worksheet")
    assert r_xlsx.status_code == 200
    assert r_xlsx.json()["path"].endswith("holdout_worksheet_rr_ho_target_12345678901.xlsx")
    assert RuntimePath(r_xlsx.json()["path"]).read_bytes()[:2] == b"PK"


@pytest.mark.asyncio
async def test_export_worksheet_single_source_and_non_dict_or_missing_meta(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify worksheet default source resolves to single-source name and handles missing or non-dict Meta.draft_config_json."""
    import csv
    import io

    from sqlalchemy import text

    from fused_engine.storage.models import Meta

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ent (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_ent VALUES ('1', 'Ada'), ('2', 'Bob')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "ent"}], "link_mode": "dedupe_only"}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.execute(text("UPDATE meta SET draft_config_json = '[\"not_a_dict\"]' WHERE id = 1"))
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True),
                LabelSet(id="ls_ssw", name="Ssw", kind="human"),
            ]
        )
        s.flush()
        s.add(
            ReviewRound(
                id="rr_ssw", label_set_id="ls_ssw", model_in_version="v1", status="in_progress", record_ids_json=["1:2"]
            )
        )
        s.commit()

    p1 = tmp_path / "ssw1.csv"
    r1 = await client.post(
        "/api/v1/review/rounds/rr_ssw/export-worksheet", json={"destination_path": str(p1), "format": "csv"}
    )
    assert r1.status_code == 200
    rows1 = list(csv.DictReader(io.StringIO(p1.read_text(encoding="utf-8"))))
    assert (rows1[0]["source_dataset_l"], rows1[0]["source_dataset_r"]) == ("ent", "ent")

    with temp_project_store.get_sqlite_session() as s:
        meta = s.get(Meta, 1)
        if meta is not None:
            s.delete(meta)
            s.commit()
    p2 = tmp_path / "ssw2.csv"
    assert (
        await client.post(
            "/api/v1/review/rounds/rr_ssw/export-worksheet", json={"destination_path": str(p2), "format": "csv"}
        )
    ).status_code == 200


@pytest.mark.asyncio
async def test_auto_label_custom_sp_cols_anchor_priority_and_source_filters(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify custom scored_pairs IDs, anchor prio=0>1, right/alpha source predicates, cid_l>cid_r score, scores_visible, and multi-char self-pair."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_alpha (rec_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_alpha VALUES ('alpha:1', 'c2'), ('1', 'c2'), ('2', 'c1'), ('10', 'c2'), ('88', 'c2'), ('alpha:88', 'c1'), ('99', 'c2'), ('user_100', 'c1'), ('', 'c1'); "
        "CREATE TABLE src_beta (rec_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_beta VALUES ('1', 'c9'), ('3', 'c2'), ('4', 'c1'), ('5', 'c2'), ('10', 'c9'); "
        "CREATE TABLE src_gamma (rec_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_gamma VALUES ('2', 'c2'), ('9', 'c1'), ('20', 'c1'), ('21', 'c1'), ('22', 'c1'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, rec_id_l VARCHAR, source_dataset_r VARCHAR, rec_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES "
        "('alpha', 'alpha:1', 'beta', '4', 9.0), "
        "('alpha', '1', 'beta', '3', 8.0), "
        "('alpha', '88', 'beta', '4', 8.0), "
        "('alpha', 'alpha:99', 'beta', '999', 9.0), "
        "('alpha', '99', 'beta', '4', 8.0), "
        "('alpha', '', 'beta', '4', 9.0), "
        "('gamma', '9', 'beta', '5', 9.0), "
        "('alpha', '10', 'gamma', '20', 9.0), "
        "('beta', '10', 'gamma', '21', 9.0), "
        "('custom_src', '11', 'gamma', '22', 9.0)"
    )
    con.execute(
        "CREATE TABLE src_custom_src (rec_id VARCHAR, cluster VARCHAR); INSERT INTO src_custom_src VALUES ('11', 'c1')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "unique_id_column_name": "rec_id",
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "alpha"}, {"name": "beta"}, {"name": "gamma"}, {"name": "custom_src"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_anc", name="Anc", kind="simulation"),
                ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_anc",
                    label_set_id="ls_anc",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=[
                        "",
                        "alpha:1",
                        "alpha:88",
                        "alpha:99",
                        "alpha:5",
                        "alpha:10",
                        "default:11",
                        "alpha:2:alpha:10",
                        "alpha:user_100:alpha:user_100",
                    ],
                )
            ]
        )
        s.commit()

    r = await client.post("/api/v1/review/rounds/rr_anc/auto-label")
    assert r.status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        lbls = {
            (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r): (lbl.clerical_match_score, lbl.scores_visible)
            for lbl in s.query(Label).filter(Label.round_id == "rr_anc").all()
        }
    assert lbls[("alpha", "alpha:1", "beta", "4")] == (0.0, False)
    assert ("alpha", "1", "beta", "3") not in lbls
    assert ("alpha", "88", "beta", "4") not in lbls
    assert ("alpha", "99", "beta", "4") not in lbls
    assert ("alpha", "", "beta", "4") not in lbls
    assert ("beta", "5", "gamma", "9") not in lbls
    assert ("alpha", "10", "gamma", "20") in lbls
    assert ("beta", "10", "gamma", "21") not in lbls
    assert ("custom_src", "11", "gamma", "22") in lbls
    assert lbls[("alpha", "2", "alpha", "10")] == (0.0, False)
    assert ("alpha", "user_100", "alpha", "user_100") not in lbls


@pytest.mark.asyncio
async def test_auto_label_meta_truth_and_link_type_cardinality(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify meta truth fallback, non-interned __none__, and single-table link_mode cardinality enforcement."""
    from sqlalchemy import text

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, Meta_Cluster VARCHAR, Truth_Cluster VARCHAR, cluster VARCHAR); INSERT INTO src_a VALUES ('1', 'c1', 'c1', 'c1'), ('2', 'c1', 'c1', 'c1')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}], "link_mode": "dedupe_only"}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.execute(text('UPDATE meta SET draft_config_json = \'{"truth_col": "Meta_Cluster"}\' WHERE id = 1'))
        s.add_all(
            [
                LabelSet(id="ls_mt", name="Mt", kind="simulation"),
                ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True),
            ]
        )
        s.flush()
        s.add(
            ReviewRound(
                id="rr_mt1", label_set_id="ls_mt", model_in_version="v1", status="in_progress", record_ids_json=["1:2"]
            )
        )
        s.commit()
    assert (await client.post("/api/v1/review/rounds/rr_mt1/auto-label")).status_code == 200

    temp_project_store.write_config({**temp_project_store.read_config(), "truth_col": "Truth_Cluster"})
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ReviewRound(
                id="rr_tc", label_set_id="ls_mt", model_in_version="v1", status="in_progress", record_ids_json=["1:2"]
            )
        )
        s.commit()
    assert (await client.post("/api/v1/review/rounds/rr_tc/auto-label")).status_code == 200

    cfg_no_tc = {k: v for k, v in temp_project_store.read_config().items() if k != "truth_col"}
    temp_project_store.write_config({**cfg_no_tc, "sources": [{"name": "a"}], "link_mode": "dedupe_only"})
    with temp_project_store.get_sqlite_session() as s:
        s.execute(text('UPDATE meta SET draft_config_json = \'{"truth_col": "__none__"}\' WHERE id = 1'))
        s.add(
            ReviewRound(
                id="rr_nn", label_set_id="ls_mt", model_in_version="v1", status="in_progress", record_ids_json=["1:2"]
            )
        )
        s.commit()
    assert (await client.post("/api/v1/review/rounds/rr_nn/auto-label")).json()["code"] == "MISSING_TRUTH_COLUMN"

    with temp_project_store.get_sqlite_session() as s:
        s.execute(text("UPDATE meta SET draft_config_json = '[\"bad\"]' WHERE id = 1"))
        s.commit()
    con.execute(
        "DROP TABLE src_a; CREATE TABLE src_a (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_a SELECT i::VARCHAR, 'SAME' FROM range(10005) t(i)"
    )
    temp_project_store.write_config({"link_mode": "link_only"})
    assert (await client.post("/api/v1/review/rounds/rr_nn/auto-label")).json()["code"] == "TRUTH_CLUSTER_EXPLOSION"


@pytest.mark.asyncio
async def test_auto_label_multi_source_prefix_dedup_and_fallback(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify two-table link_only mode, src_ prefix truth matching, multi-source seen_pairs dedup, and endpoint fallback."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.storage.models import Meta

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_a SELECT i::VARCHAR, 'SAME' FROM range(10005) t(i)"
    )
    con.execute(
        "CREATE TABLE src_b (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_b VALUES ('u1', 'c9'), ('u3', 'c1'), ('u9', 'c1')"
    )
    con.execute("INSERT INTO src_a VALUES ('u1', 'c1'), ('b2', 'c1'), ('b9', 'c1')")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "src_a"}, {"name": "src_b"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        meta = s.get(Meta, 1)
        if meta is not None:
            s.delete(meta)
        s.add_all(
            [
                LabelSet(id="ls_ms2", name="Ms2", kind="simulation"),
                ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True),
            ]
        )
        s.flush()
        s.add(
            ReviewRound(
                id="rr_ms2",
                label_set_id="ls_ms2",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=["a:b2:b:u1", "a:b9:b:u9", "default:u3:a:b2", "a:u1:b:u3"],
            )
        )
        s.flush()
        s.add_all(
            [
                Label(
                    id="l_ms1",
                    label_set_id="ls_ms2",
                    round_id="rr_ms2",
                    uid_l="b2",
                    src_l="src_a",
                    uid_r="u1",
                    src_r="src_b",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="manual",
                ),
                Label(
                    id="l_ms2",
                    label_set_id="ls_ms2",
                    round_id="rr_ms2",
                    uid_l="b9",
                    src_l="default",
                    uid_r="u9",
                    src_r="src_b",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="manual",
                ),
            ]
        )
        s.commit()
    rdir = temp_project_store.project_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {"source_dataset_l": ["default"], "unique_id_l": ["u3"], "source_dataset_r": ["a"], "unique_id_r": ["b2"]}
        ),
        rdir / "round_rr_ms2_candidates.parquet",
    )
    r_ms2 = await client.post("/api/v1/review/rounds/rr_ms2/auto-label")
    assert (r_ms2.status_code, r_ms2.json()["labeled_count"]) == (200, 5)
    with temp_project_store.get_sqlite_session() as s:
        ms2_scores = {
            (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r): lbl.clerical_match_score
            for lbl in s.query(Label).filter(Label.round_id == "rr_ms2").all()
        }
    assert ms2_scores[("a", "u1", "b", "u3")] == 1.0


@pytest.mark.asyncio
async def test_auto_label_single_source_dedup_and_long_colon_known_pairs(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify single-source seen_pairs source matching, lookup_truth cross-source block, and known_pairs >20-colon UID lookup."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    ul = ":".join(["a"] * 22)
    ur = ":".join(["b"] * 22)
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_alpha (unique_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_alpha VALUES ('1', 'c1'), ('2', 'c1'), ('3', 'c2'), ('4', 'c2'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR); "
        "INSERT INTO scored_pairs VALUES ('zeta', '1', 'alpha', '2')"
    )
    con.execute("INSERT INTO src_alpha VALUES (?, 'c1'), (?, 'c1')", [ul, ur])
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "alpha"}], "link_mode": "dedupe_only"}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_ss9", name="Ss9", kind="simulation"),
                ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ss_d",
                    label_set_id="ls_ss9",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["alpha:1:alpha:2", "alpha:3:alpha:4"],
                ),
                ReviewRound(
                    id="rr_ss_blk",
                    label_set_id="ls_ss9",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["1"],
                ),
                ReviewRound(
                    id="rr_kp22",
                    label_set_id="ls_ss9",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=[f"{ul}:{ur}"],
                ),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    id="l_ss_b",
                    label_set_id="ls_ss9",
                    round_id="rr_ss_d",
                    uid_l="1",
                    src_l="beta",
                    uid_r="2",
                    src_r="beta",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="manual",
                ),
                Label(
                    id="l_ss_z",
                    label_set_id="ls_ss9",
                    round_id="rr_ss_d",
                    uid_l="3",
                    src_l="legacy_z",
                    uid_r="4",
                    src_r="legacy_z",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="manual",
                ),
            ]
        )
        s.commit()

    r_d = await client.post("/api/v1/review/rounds/rr_ss_d/auto-label")
    assert (r_d.status_code, r_d.json()["labeled_count"]) == (200, 4)
    r_blk = await client.post("/api/v1/review/rounds/rr_ss_blk/auto-label")
    assert (r_blk.status_code, r_blk.json()["labeled_count"]) == (200, 0)

    rdir = temp_project_store.project_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": [ul], "unique_id_r": [ur]}), rdir / "round_rr_kp22_candidates.parquet")
    r_kp = await client.post("/api/v1/review/rounds/rr_kp22/auto-label")
    assert (r_kp.status_code, r_kp.json()["labeled_count"]) == (200, 1)


def _slt_exact_comp(col: str) -> dict[str, Any]:
    return {
        "output_column_name": col,
        "comparison_levels": [
            {"sql_condition": f'"{col}_l" IS NULL OR "{col}_r" IS NULL', "is_null_level": True},
            {"sql_condition": f'"{col}_l" = "{col}_r"'},
            {"sql_condition": "ELSE"},
        ],
    }


def _parse_slt_html(html_text: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    recs_m = re.search(r"window\.pairwise_comparison_data_from_splink = (\[[\s\S]*?\]);", html_text)
    set_m = re.search(r"window\.splink_settings_from_splink = (\{[\s\S]*?\});", html_text)
    assert recs_m is not None
    assert set_m is not None
    return json.loads(recs_m.group(1)), json.loads(set_m.group(1))


def _non_self_slt_rows(recs: list[dict[str, Any]], uid_col: str = "unique_id") -> list[dict[str, Any]]:
    kl, kr = f"{uid_col}_l", f"{uid_col}_r"
    return [
        r
        for r in recs
        if str(r.get(kl)) != str(r.get(kr)) or str(r.get("source_dataset_l")) != str(r.get("source_dataset_r"))
    ]


async def _fetch_slt_page(
    client: AsyncClient,
    ticket_params: dict[str, Any],
    *,
    page_params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[dict[str, Any], Any]:
    tk_resp = await client.get("/api/v1/review/tool-ticket", params=ticket_params, headers=headers)
    assert tk_resp.status_code == 200
    tk = tk_resp.json()
    pg = await client.get(tk["url"], params=page_params)
    assert pg.status_code == 200
    return tk, pg


def test_review_tickets_store_eviction_expiry_and_project_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TicketStore clock boundaries, capacity eviction, non-interned project_key matching, and None-key isolation."""
    from fused_engine.api.routers.review_tickets import TicketStore

    now = [1000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    ts = TicketStore(max_capacity=2)
    p1_a, p1_b = "".join(["p", "1"]), "".join(["p", "1"])

    t_zero, nonce = ts.issue_ticket_with_nonce("rz", ttl_seconds=0.0, project_key=p1_a)
    assert len(nonce) == 32
    t_same, _ = ts.issue_ticket_with_nonce("rs", ttl_seconds=10.0, project_key=p1_b)
    info_zero = ts.validate_and_consume(t_zero, project_key=p1_b)
    assert info_zero is not None
    assert info_zero["scores_visible"] is False
    assert ts.validate_and_consume(t_same, project_key=p1_a) is not None

    t_exp, _ = ts.issue_ticket_with_nonce("re", ttl_seconds=1.0, project_key="p1")
    now[0] = 1002.0
    t_a, _ = ts.issue_ticket_with_nonce("ra", ttl_seconds=50.0, project_key="p1")
    t_b, _ = ts.issue_ticket_with_nonce("rb", ttl_seconds=50.0, project_key="p1")
    assert ts.validate_and_consume(t_exp, project_key="p1") is None
    t_c, _ = ts.issue_ticket_with_nonce("rc", ttl_seconds=50.0, project_key="p1")
    assert ts.validate_and_consume(t_a, project_key="p1") is None

    t_none, _ = ts.issue_ticket_with_nonce("rn", ttl_seconds=50.0, project_key=None)
    assert ts.validate_and_consume(t_none, project_key=None) is not None
    t_none2, _ = ts.issue_ticket_with_nonce("rn2", ttl_seconds=50.0, project_key=None)
    assert ts.validate_and_consume(t_b, project_key=None) is None
    assert ts.validate_and_consume("missing", project_key="p2") is None
    assert ts.validate_and_consume(t_c, project_key="p1") is None
    assert ts.validate_and_consume(t_none2, project_key="p2") is not None

    t_lo, _ = ts.issue_ticket_with_nonce("rlo", ttl_seconds=5.0, project_key="a")
    assert ts.validate_and_consume(t_lo, project_key="b") is None
    t_hi, _ = ts.issue_ticket_with_nonce("rhi", ttl_seconds=5.0, project_key="b")
    assert ts.validate_and_consume(t_hi, project_key="a") is None
    t_hi2, _ = ts.issue_ticket_with_nonce("rhi2", ttl_seconds=5.0, project_key="b")
    now[0] = 1007.0
    assert ts.validate_and_consume(t_hi2, project_key="b") is not None

    t_exact, _ = ts.issue_ticket_with_nonce("rex", ttl_seconds=5.0, project_key="p3")
    now[0] = 1012.0
    assert ts.validate_and_consume(t_exact, project_key="p3") is not None
    t_past, _ = ts.issue_ticket_with_nonce("rpa", ttl_seconds=5.0, project_key="p3")
    now[0] = 1017.1
    assert ts.validate_and_consume(t_past, project_key="p3") is None


def test_review_tickets_store_defaults_and_cross_project_purge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TicketStore default 1000-capacity, 60s TTL, exact expiry retention, and p2->p1 cross-project purge."""
    from fused_engine.api.routers.review_tickets import TicketStore

    now = [2000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    ts_def = TicketStore()
    t_d0, _ = ts_def.issue_ticket_with_nonce("d0")
    t_ds = [ts_def.issue_ticket_with_nonce(f"d{i}")[0] for i in range(1, 1001)]
    assert ts_def.validate_and_consume(t_d0) is None
    assert ts_def.validate_and_consume(t_ds[0]) is not None
    t_ttl, _ = ts_def.issue_ticket_with_nonce("dttl")
    now[0] = 2060.0
    assert ts_def.validate_and_consume(t_ttl) is not None
    now[0] = 2000.0
    t_ttl2, _ = ts_def.issue_ticket_with_nonce("dttl2")
    now[0] = 2060.1
    assert ts_def.validate_and_consume(t_ttl2) is None

    ts_purge = TicketStore(max_capacity=2)
    now[0] = 3000.0
    tp_eq, _ = ts_purge.issue_ticket_with_nonce("peq", ttl_seconds=10.0, project_key="p2")
    now[0] = 3010.0
    tp_1, _ = ts_purge.issue_ticket_with_nonce("p1", ttl_seconds=50.0, project_key="p2")
    assert ts_purge.validate_and_consume(tp_eq, project_key="p2") is not None
    tp_exp2, _ = ts_purge.issue_ticket_with_nonce("pex", ttl_seconds=1.0, project_key="p2")
    now[0] = 3011.1
    tp_2, _ = ts_purge.issue_ticket_with_nonce("p2", ttl_seconds=50.0, project_key="p2")
    assert ts_purge.validate_and_consume(tp_exp2, project_key="p2") is None
    assert ts_purge.validate_and_consume(tp_1, project_key="p2") is not None

    tp_sw, _ = ts_purge.issue_ticket_with_nonce("psw", ttl_seconds=50.0, project_key="p2")
    tp_none_sw, _ = ts_purge.issue_ticket_with_nonce("pnsw", ttl_seconds=50.0, project_key=None)
    assert ts_purge.validate_and_consume(tp_none_sw, project_key="p1") is not None
    assert ts_purge.validate_and_consume(tp_sw, project_key="p2") is None
    assert ts_purge.validate_and_consume(tp_2, project_key="p2") is None

    ts_fresh = TicketStore(max_capacity=2)
    t_fn, _ = ts_fresh.issue_ticket_with_nonce("fn", project_key=None)
    assert ts_fresh.validate_and_consume("missing", project_key="b") is None
    assert ts_fresh.validate_and_consume(t_fn, project_key="b") is not None
    t_p1, _ = ts_fresh.issue_ticket_with_nonce("p1", project_key="p1")
    assert ts_fresh.validate_and_consume(t_p1, project_key="".join(["p", "1"])) is not None

    tp_a, _ = ts_purge.issue_ticket_with_nonce("pa", ttl_seconds=50.0, project_key="a")
    tp_b, _ = ts_purge.issue_ticket_with_nonce("pb", ttl_seconds=50.0, project_key="b")
    assert ts_purge.validate_and_consume(tp_a, project_key="a") is None
    assert ts_purge.validate_and_consume(tp_b, project_key=None) is None


@pytest.mark.asyncio
async def test_review_tickets_dev_ports_ttl_and_visibility_flags(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify FUSE_DEV_MODE port bounds (0/1/65535/65536), TTL 60s expiry, holdout-free visibility matrix, and sqlite error fallback."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_t (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_t VALUES ('1','Ada'),('2','Ada')")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('1','2',3.2,0.9)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "t"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.commit()

    monkeypatch.setenv("FUSE_DEV_MODE", "".join(["1"]))
    for bad_port in ("0", "65536"):
        monkeypatch.setenv("FUSED_FRONTEND_PORT", bad_port)
        resp = await client.get("/api/v1/review/tool-ticket", headers={"Origin": f"http://127.0.0.1:{bad_port}"})
        assert resp.status_code == 403
    for ok_port, host in (("1", "127.0.0.1"), ("65535", "localhost")):
        monkeypatch.setenv("FUSED_FRONTEND_PORT", ok_port)
        tk, pg = await _fetch_slt_page(client, {"record_id": "1:2"}, headers={"Origin": f"http://{host}:{ok_port}"})
        assert len(tk["nonce"]) == 32
        assert tk["expires_in_s"] == 60
        assert f"http://{host}:{ok_port}" in pg.headers["content-security-policy"]

    _, pg_def = await _fetch_slt_page(client, {"record_id": "1:2"}, page_params={"scores_visible": True})
    assert "const FUSE_HOLDOUT_LOCKED = false;" in pg_def.text
    assert '<body class="scores-hidden">' in pg_def.text

    _, pg_vis = await _fetch_slt_page(client, {"record_id": "1:2", "scores_visible": True})
    assert '<body class="scores-hidden">' not in pg_vis.text
    recs_vis, _ = _parse_slt_html(pg_vis.text)
    assert _non_self_slt_rows(recs_vis)[0]["fn_l"] == "Ada"

    _, pg_hide = await _fetch_slt_page(
        client, {"record_id": "1:2", "scores_visible": True}, page_params={"scores_visible": False}
    )
    assert '<body class="scores-hidden">' in pg_hide.text

    now = [2000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    tk_ok = (await client.get("/api/v1/review/tool-ticket", params={"record_id": "1:2"})).json()
    now[0] = 2059.5
    assert (await client.get(tk_ok["url"])).status_code == 200
    now[0] = 2000.0
    tk_late = (await client.get("/api/v1/review/tool-ticket", params={"record_id": "1:2"})).json()
    now[0] = 2060.5
    assert (await client.get(tk_late["url"])).status_code == 401

    monkeypatch.setattr(
        "fused_engine.api.routers.review_tickets.has_blind_locked_holdout_round",
        lambda _s: (_ for _ in ()).throw(RuntimeError("db down")),
    )
    _, pg_err = await _fetch_slt_page(client, {"record_id": "1:2", "scores_visible": True})
    assert "const FUSE_HOLDOUT_LOCKED = false;" in pg_err.text


@pytest.mark.asyncio
async def test_review_tickets_settings_resolution_and_target_pair_matching(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify settings fallback/stripping/model selection and exact target_pair matching across reversed, competing, alias, and absent pairs."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_crm (person_id VARCHAR, fn VARCHAR, ln VARCHAR); "
        "INSERT INTO src_crm VALUES ('1','Ada','Lovelace'),('7','Grace','Hopper')"
    )
    con.execute(
        "CREATE TABLE src_erp (person_id VARCHAR, fn VARCHAR, ln VARCHAR); "
        "INSERT INTO src_erp VALUES ('2','TargetTwo','Byron'),('8','TargetEight','Murray'),('9','DecoyNine','X')"
    )
    con.execute(
        "CREATE TABLE src_other (person_id VARCHAR, fn VARCHAR, ln VARCHAR); INSERT INTO src_other VALUES ('2','WrongOther','Two')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (src_l VARCHAR, person_id_l VARCHAR, src_r VARCHAR, person_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES "
        "('erp','2','norm_crm','1',4.2),('crm','1','erp','9',9.5),('crm','1','other','2',8.5),('default','7','erp','8',2.2)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "sources": [
                {"name": "crm", "unique_id_col": "person_id"},
                {"name": "erp", "unique_id_col": "person_id"},
                {"name": "other", "unique_id_col": "person_id"},
            ],
            "comparisons": [_slt_exact_comp("fn")],
            "blocking": ["l.fn = r.fn"],
        }
    )

    _, pg_nomv = await _fetch_slt_page(client, {"record_id": "crm:1:erp:2", "scores_visible": True})
    recs0, set0 = _parse_slt_html(pg_nomv.text)
    assert set0["unique_id_column_name"] == "person_id"
    assert set0["blocking_rules_to_generate_predictions"] == ["l.fn = r.fn"]
    row0 = _non_self_slt_rows(recs0, "person_id")[0]
    assert {row0["fn_l"], row0["fn_r"]} == {"Ada", "TargetTwo"}

    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="h1",
                    settings_json={
                        "__fuse_secret": 1,
                        "unique_id_column_name": "unique_id",
                        "comparisons": [_slt_exact_comp("fn")],
                    },
                ),
                ModelVersion(
                    version="v2",
                    kind="em",
                    blocking_hash="h2",
                    applied=True,
                    settings_json={"unique_id_column_name": "mv_uid", "comparisons": [_slt_exact_comp("ln")]},
                ),
            ]
        )
        s.commit()

    _, pg_v1 = await _fetch_slt_page(
        client, {"record_id": "crm:7:erp:8", "model_version": "v1", "scores_visible": True}
    )
    recs1, set1 = _parse_slt_html(pg_v1.text)
    assert "__fuse_secret" not in set1
    assert set1["unique_id_column_name"] == "person_id"
    assert set1["comparisons"][0]["output_column_name"] == "fn"
    row1 = _non_self_slt_rows(recs1, "person_id")[0]
    assert {row1["fn_l"], row1["fn_r"]} == {"Grace", "TargetEight"}

    _, pg_ws = await _fetch_slt_page(client, {"record_id": "crm:1:erp:99", "model_version": "  "})
    recs_ws, set_ws = _parse_slt_html(pg_ws.text)
    assert set_ws["unique_id_column_name"] == "mv_uid"
    assert set_ws["comparisons"][0]["output_column_name"] == "ln"
    assert len(_non_self_slt_rows(recs_ws, "mv_uid")) == 1

    with temp_project_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        mv2.settings_json = {"unique_id_column_name": "  ", "comparisons": [_slt_exact_comp("ln")]}
        s.commit()
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "crm", "unique_id_col": "person_id"}],
        }
    )
    _, pg_ss = await _fetch_slt_page(client, {"record_id": "1:7"})
    recs_ss, set_ss = _parse_slt_html(pg_ss.text)
    assert set_ss["unique_id_column_name"] == "person_id"
    non_self_ss = _non_self_slt_rows(recs_ss, "person_id")
    assert len(non_self_ss) == 1
    assert {non_self_ss[0]["person_id_l"], non_self_ss[0]["person_id_r"]} == {"1", "7"}


@pytest.mark.asyncio
async def test_review_tickets_candidate_parquets_ordering_and_seed_pairs(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify candidate parquet mtime[:2] + corrupt skip, anchor_uid sort priority, is_bridge multi-row vs [:1], and _seed_known_pairs fallback."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_crm (unique_id VARCHAR, fn VARCHAR); "
        "INSERT INTO src_crm VALUES ('1','Ada'),('old_u','OldRec'),('mid_u','MidRec'),('new_u','NewRec')"
    )
    con.execute(
        "CREATE TABLE src_erp (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_erp VALUES ('2','B2'),('3','B3'),('4','B4'),('99','B99')"
    )
    con.execute("CREATE TABLE src_other (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_other VALUES ('4','O4')")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "crm"}, {"name": "erp"}, {"name": "other"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    rdir = temp_project_store.project_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    base_ts = time.time()
    for stem, uid, offset in (("old", "old_u", -300), ("mid", "mid_u", -200), ("new", "new_u", -100)):
        p = rdir / f"round_{stem}_candidates.parquet"
        pq.write_table(
            pa.table(
                {
                    "source_dataset_l": ["crm"],
                    "unique_id_l": [uid],
                    "source_dataset_r": ["erp"],
                    "unique_id_r": ["2"],
                    "match_weight": [1.5],
                }
            ),
            p,
        )
        os.utime(p, (base_ts + offset, base_ts + offset))
    (rdir / "round_bad.tmp_candidates.parquet").write_bytes(b"NOT_PARQUET")
    os.utime(rdir / "round_bad.tmp_candidates.parquet", (base_ts, base_ts))

    _, pg_new = await _fetch_slt_page(client, {"record_id": "crm:new_u", "scores_visible": True})
    assert _non_self_slt_rows(_parse_slt_html(pg_new.text)[0])[0]["fn_l"] == "NewRec"
    _, pg_mid = await _fetch_slt_page(client, {"record_id": "crm:mid_u", "scores_visible": True})
    assert _non_self_slt_rows(_parse_slt_html(pg_mid.text)[0])[0]["fn_l"] == "MidRec"
    _, pg_old = await _fetch_slt_page(client, {"record_id": "crm:old_u", "scores_visible": True})
    assert "OldRec" not in pg_old.text

    (rdir / "round_corrupt_candidates.parquet").write_bytes(b"NOT_PARQUET")
    os.utime(rdir / "round_corrupt_candidates.parquet", (base_ts + 50, base_ts + 50))
    _, pg_new2 = await _fetch_slt_page(client, {"record_id": "crm:new_u", "scores_visible": True})
    assert _non_self_slt_rows(_parse_slt_html(pg_new2.text)[0])[0]["fn_l"] == "NewRec"

    pq.write_table(
        pa.table(
            {
                "anchor_uid": ["norm_crm:1"],
                "source_dataset_l": ["src_crm"],
                "unique_id_l": ["1"],
                "source_dataset_r": ["erp"],
                "unique_id_r": ["2"],
                "match_weight": [4.1],
            }
        ),
        rdir / "round_rr_anc_candidates.parquet",
    )
    _, pg_anc_norm = await _fetch_slt_page(
        client, {"record_id": "src_crm:1", "round_id": "rr_anc", "scores_visible": True}
    )
    assert _non_self_slt_rows(_parse_slt_html(pg_anc_norm.text)[0])[0]["fn_l"] == "Ada"

    pq.write_table(
        pa.table(
            {
                "anchor_uid": ["crm:9", "crm:1", "crm:1", "crm:1"],
                "source_dataset_l": ["crm", "crm", "crm", "erp"],
                "unique_id_l": ["1", "1", "1", "1"],
                "source_dataset_r": ["erp", "erp", "erp", "other"],
                "unique_id_r": ["99", "2", "3", "4"],
                "match_weight": [9.5, 1.0, 5.0, 9.9],
            }
        ),
        rdir / "round_rr_ord_candidates.parquet",
    )
    _, pg_br = await _fetch_slt_page(
        client, {"record_id": "crm:1", "round_id": "rr_ord", "queue_source": "bridge", "scores_visible": True}
    )
    br_rows = _non_self_slt_rows(_parse_slt_html(pg_br.text)[0])
    assert [r["unique_id_l"] if r["unique_id_r"] == "1" else r["unique_id_r"] for r in br_rows] == ["3", "2", "99"]

    _, pg_one = await _fetch_slt_page(client, {"record_id": "crm:1", "round_id": "rr_ord", "scores_visible": True})
    one_rows = _non_self_slt_rows(_parse_slt_html(pg_one.text)[0])
    assert len(one_rows) == 1
    assert (one_rows[0]["unique_id_l"] if one_rows[0]["unique_id_r"] == "1" else one_rows[0]["unique_id_r"]) == "3"

    for tbl in ("src_crm", "src_erp", "src_other"):
        con.execute(f"DROP TABLE {tbl}")
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('default','x:a:b','default','y:c',3.5)"
    )
    _, pg_seed = await _fetch_slt_page(client, {"record_id": "x:a:b:y:c", "scores_visible": True})
    seed_rows = _non_self_slt_rows(_parse_slt_html(pg_seed.text)[0])
    assert len(seed_rows) == 1
    assert seed_rows[0]["match_weight"] == pytest.approx(3.5)
    assert seed_rows[0]["unique_id_l"] == "x:a:b"


@pytest.mark.asyncio
async def test_review_tickets_hydration_case_uid_and_in_memory_fallback(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fallback_ucol case/custom overrides, wide mk backfill, and in-memory score_pairs_wide error fallback."""
    from fused_engine.api.routers import review as rev_mod

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_case (\"PERSON_ID\" VARCHAR, fn VARCHAR); INSERT INTO src_case VALUES ('1','Alice'),('2','Alicia')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, person_id_l VARCHAR, source_dataset_r VARCHAR, person_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('default','1','case','2',2.75,0.88)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "case"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="hc",
                applied=True,
                settings_json={"unique_id_column_name": "person_id", "comparisons": [_slt_exact_comp("fn")]},
            )
        )
        s.commit()

    _, pg_case = await _fetch_slt_page(client, {"record_id": "1:2", "scores_visible": True})
    recs_c, set_c = _parse_slt_html(pg_case.text)
    assert set_c["unique_id_column_name"] == "PERSON_ID"
    row_c = _non_self_slt_rows(recs_c, "PERSON_ID")[0]
    assert {row_c["fn_l"], row_c["fn_r"]} == {"Alice", "Alicia"}

    with monkeypatch.context() as mp:
        mp.setattr(
            rev_mod,
            "score_pairs_wide",
            lambda **kw: [{"PERSON_ID_l": "1", "PERSON_ID_r": "2", "fn_l": "Alice", "fn_r": "Alicia"}],
        )
        _, pg_fill = await _fetch_slt_page(client, {"record_id": "1:2", "scores_visible": True})
        fill_row = _non_self_slt_rows(_parse_slt_html(pg_fill.text)[0], "PERSON_ID")[0]
        assert fill_row["match_weight"] == pytest.approx(2.75)
        assert fill_row["match_probability"] == pytest.approx(0.88)

    with ProjectStore(":memory:", in_memory=True) as mem:
        mem.initialize_layout("Mem")
        mcon = mem.get_duckdb_connection()
        mcon.execute("CREATE TABLE src_row (__row BIGINT, fn VARCHAR); INSERT INTO src_row VALUES (1,'One'),(2,'Two')")
        mcon.execute(
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',1.9)"
        )
        mem.write_config(
            {
                **mem.read_config(),
                "link_mode": "dedupe_only",
                "sources": [{"name": "row"}],
                "comparisons": [{"output_column_name": "fn", "comparison_levels": [{"sql_condition": "BAD SQL ((("}]}],
            }
        )
        tid_m, _ = ticket_store.issue_ticket_with_nonce("1:2", scores_visible=True, project_key=f"mem:{id(mem)}")
        pg_mem = get_tool_page(tid_m, store=mem)
        mem_rows = _non_self_slt_rows(_parse_slt_html(bytes(pg_mem.body).decode("utf-8"))[0])
        assert mem_rows[0]["match_weight"] == pytest.approx(1.9)


@pytest.mark.asyncio
async def test_review_tickets_multisource_hydration_and_bridge_synthesis(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify prefixed/stripped multi-source hydration, pending BridgeResolution lookup, and bridge cluster synthesis with weights."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_crm (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_crm VALUES ('1','Ada'),('3','CrmThree'),('5','CrmFive')"
    )
    con.execute(
        "CREATE TABLE norm_erp (unique_id VARCHAR, fn VARCHAR); INSERT INTO norm_erp VALUES ('erp:2','ErpTwo'),('erp:3','ErpThree')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (src_l VARCHAR, unique_id_l VARCHAR, src_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_crm','crm:1','src_erp','2',6.1)"
    )
    con.execute(
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO clusters_v1 VALUES ('c9','3','erp'),('c9','3','crm'),('c9','crm:1',NULL),('c9','5',NULL)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "crm"}, {"name": "erp"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="hc",
                applied=True,
                settings_json={"unique_id_column_name": "unique_id", "comparisons": [_slt_exact_comp("fn")]},
            )
        )
        s.add(Job(id="j_br2", kind="incremental", status="completed"))
        s.flush()
        s.add_all(
            [
                BridgeResolution(
                    id="br_old",
                    incremental_job_id="j_br2",
                    uid="3",
                    src="erp",
                    candidate_cluster_ids_json=["c9"],
                    status="resolved",
                ),
                BridgeResolution(
                    id="br_pend",
                    incremental_job_id="j_br2",
                    uid="erp:3",
                    src="src_erp",
                    candidate_cluster_ids_json=[{"id": "c9", "weight": 4.75}],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_def",
                    incremental_job_id="j_br2",
                    uid="5",
                    src="default",
                    candidate_cluster_ids_json=["c9"],
                    status="pending",
                ),
            ]
        )
        s.commit()

    _, pg_ms = await _fetch_slt_page(client, {"record_id": "crm:1:erp:2", "scores_visible": True})
    ms_row = _non_self_slt_rows(_parse_slt_html(pg_ms.text)[0])[0]
    assert {ms_row["fn_l"], ms_row["fn_r"]} == {"Ada", "ErpTwo"}

    _, pg_br_uid = await _fetch_slt_page(
        client, {"record_id": "erp:3", "queue_source": "bridge", "scores_visible": True}
    )
    br_uid_rows = _non_self_slt_rows(_parse_slt_html(pg_br_uid.text)[0])
    assert len(br_uid_rows) == 3

    _, pg_br_def = await _fetch_slt_page(
        client, {"bridge_id": "br_def", "queue_source": "bridge", "scores_visible": True}
    )
    br_def_rows = _non_self_slt_rows(_parse_slt_html(pg_br_def.text)[0])
    assert len(br_def_rows) == 4

    with temp_project_store.get_sqlite_session() as s:
        mv = s.get(ModelVersion, "v1")
        assert mv is not None
        mv.settings_json = {
            "unique_id_column_name": "unique_id",
            "comparisons": [{"output_column_name": "fn", "comparison_levels": [{"sql_condition": "BAD SQL ((("}]}],
        }
        s.commit()
    _, pg_br_w = await _fetch_slt_page(client, {"record_id": "erp:3", "queue_source": "bridge", "scores_visible": True})
    br_w_rows = _non_self_slt_rows(_parse_slt_html(pg_br_w.text)[0])
    assert len(br_w_rows) == 3
    assert all(r["match_weight"] == pytest.approx(4.75) for r in br_w_rows)


@pytest.mark.asyncio
async def test_review_tickets_hydration_pk_override_link_type_and_temp_dir(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 1-source custom PK override, __row preservation, 2-source link_type/PK rules, and disk vs memory temp_dir."""
    from fused_engine.api.routers import review as rev_mod

    seen_temps: list[Path] = []
    real_spw = rev_mod.score_pairs_wide

    def _spy_spw(**kw: Any) -> list[dict[str, Any]]:
        seen_temps.append(Path(kw["temp_dir"]))
        return real_spw(**kw)

    monkeypatch.setattr(rev_mod, "score_pairs_wide", _spy_spw)

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_cust (cust_id VARCHAR, fn VARCHAR); INSERT INTO src_cust VALUES ('1','Ada'),('2','Ada')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (cust_id_l VARCHAR, cust_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',3.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "cust"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="h1",
                applied=True,
                settings_json={"unique_id_column_name": "unique_id", "comparisons": [_slt_exact_comp("fn")]},
            )
        )
        s.commit()

    _, pg_1 = await _fetch_slt_page(client, {"record_id": "1:2", "scores_visible": True})
    _, set_1 = _parse_slt_html(pg_1.text)
    assert set_1["unique_id_column_name"] == "cust_id"
    assert set_1["link_type"] == "dedupe_only"
    assert seen_temps[-1] == temp_project_store.project_dir / "temp"

    con.execute("DROP TABLE src_cust; DROP TABLE scored_pairs")
    con.execute("CREATE TABLE src_row (__row BIGINT, fn VARCHAR); INSERT INTO src_row VALUES (1,'A'),(2,'A')")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',1.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "row"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    _, pg_row = await _fetch_slt_page(client, {"record_id": "1:2"})
    assert _parse_slt_html(pg_row.text)[1]["unique_id_column_name"] == "unique_id"

    con.execute("DROP TABLE src_row; DROP TABLE scored_pairs")
    con.execute("CREATE TABLE src_a (cust_id VARCHAR, fn VARCHAR); INSERT INTO src_a VALUES ('1','Ada')")
    con.execute("CREATE TABLE src_b (cust_id VARCHAR, fn VARCHAR); INSERT INTO src_b VALUES ('2','BobB')")
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, cust_id_l VARCHAR, source_dataset_r VARCHAR, cust_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('a','1','b','2',4.0),('default','1','a','2',2.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "a"}, {"name": "b"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    _, pg_ms = await _fetch_slt_page(client, {"record_id": "a:1:b:2"})
    recs_ms, set_ms = _parse_slt_html(pg_ms.text)
    assert set_ms["unique_id_column_name"] == "unique_id"
    assert set_ms["link_type"] == "link_and_dedupe"
    ms_row = _non_self_slt_rows(recs_ms)[0]
    assert {ms_row["fn_l"], ms_row["fn_r"]} == {"Ada", "BobB"}

    _, pg_1s = await _fetch_slt_page(client, {"record_id": "default:1:a:2"})
    recs_1s, _ = _parse_slt_html(pg_1s.text)
    r_1s = _non_self_slt_rows(recs_1s)[0]
    assert {r_1s["fn_l"], r_1s["fn_r"]} == {"Ada", "BobB"}

    with ProjectStore(":memory:", in_memory=True) as mem:
        mem.initialize_layout("MemT")
        mcon = mem.get_duckdb_connection()
        mcon.execute("CREATE TABLE src_t (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_t VALUES ('1','A'),('2','A')")
        mcon.execute(
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',1.0)"
        )
        mem.write_config(
            {
                **mem.read_config(),
                "link_mode": "dedupe_only",
                "sources": [{"name": "t"}],
                "comparisons": [_slt_exact_comp("fn")],
            }
        )
        tid_m, _ = ticket_store.issue_ticket_with_nonce("1:2", project_key=f"mem:{id(mem)}")
        get_tool_page(tid_m, store=mem)
        assert seen_temps[-1] == Path(tempfile.gettempdir())


@pytest.mark.asyncio
async def test_review_tickets_bridge_fallback_and_cluster_synthesis_edges(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify non-default bridge_id fallback matching scored_pairs, 2-colon UIDs, non-matching prefix, and NULL source synthesis."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_crm (unique_id VARCHAR, fn VARCHAR); "
        "INSERT INTO src_crm VALUES ('1','Ada'),('1:sub','SubAda'),('9','NineCrm'),('3:extra','OtherExtra')"
    )
    con.execute(
        "CREATE TABLE src_erp (unique_id VARCHAR, fn VARCHAR); "
        "INSERT INTO src_erp VALUES ('3','ErpThree'),('other:3','ErpOther'),('3:extra','ErpExtra')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_erp','3','crm','1',7.2)"
    )
    con.execute(
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO clusters_v1 VALUES "
        "('c_sub','3:extra','erp'),('c_sub','3:extra','crm'),('c_sub','crm:1:sub',NULL),('c_sub','9',NULL),"
        "('c_npfx','other:3','erp'),('c_npfx','3','erp'),('c_npfx','1','crm')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "crm"}, {"name": "erp"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add(Job(id="j_br3", kind="incremental", status="completed"))
        s.flush()
        s.add_all(
            [
                BridgeResolution(
                    id="br_pend",
                    incremental_job_id="j_br3",
                    uid="erp:3",
                    src="src_erp",
                    candidate_cluster_ids_json=["c_sub"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_2c",
                    incremental_job_id="j_br3",
                    uid="3:extra",
                    src="erp",
                    candidate_cluster_ids_json=["c_sub"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_npfx",
                    incremental_job_id="j_br3",
                    uid="other:3",
                    src="erp",
                    candidate_cluster_ids_json=["c_npfx"],
                    status="pending",
                ),
            ]
        )
        s.commit()

    _, pg_pend = await _fetch_slt_page(
        client, {"bridge_id": "br_pend", "queue_source": "bridge", "scores_visible": True}
    )
    pend_rows = _non_self_slt_rows(_parse_slt_html(pg_pend.text)[0])
    assert len(pend_rows) == 1
    assert {pend_rows[0]["fn_l"], pend_rows[0]["fn_r"]} == {"Ada", "ErpThree"}

    _, pg_2c = await _fetch_slt_page(
        client, {"record_id": "erp:3:extra", "queue_source": "bridge", "scores_visible": True}
    )
    rows_2c = _non_self_slt_rows(_parse_slt_html(pg_2c.text)[0])
    assert len(rows_2c) == 3
    fns_2c = {r["fn_l"] for r in rows_2c} | {r["fn_r"] for r in rows_2c}
    assert {"OtherExtra", "SubAda", "NineCrm"}.issubset(fns_2c)

    _, pg_npfx = await _fetch_slt_page(
        client, {"bridge_id": "br_npfx", "queue_source": "bridge", "scores_visible": True}
    )
    rows_npfx = _non_self_slt_rows(_parse_slt_html(pg_npfx.text)[0])
    assert len(rows_npfx) == 2


@pytest.mark.asyncio
async def test_review_tickets_candidates_source_variants_and_custom_tables(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify source_variants SQL filtering, default source matching, bare vs prefixed anchor_uid, and custom/bare tables."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE raw_custom (unique_id VARCHAR, fn VARCHAR); INSERT INTO raw_custom VALUES ('1','Ada'),('src_cust:1','SrcCust')"
    )
    con.execute(
        "CREATE TABLE bare (unique_id VARCHAR, fn VARCHAR); INSERT INTO bare VALUES ('2','ErpTarget'),('norm_bare:2','NormBare')"
    )
    con.execute(
        "CREATE TABLE src_other (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_other VALUES ('1','WrongOther')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES "
        "('other','1','bare','2',9.9),('cust','default:1','bare','2',9.8),('src_cust','src_cust:1','norm_bare','norm_bare:2',7.7),('cust','1','bare','2',10.5)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "cust", "table": "raw_custom"}, {"name": "bare"}, {"name": "other"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )

    _, pg_def = await _fetch_slt_page(client, {"record_id": "default:1:bare:2", "queue_source": "bridge"})
    def_rows = _non_self_slt_rows(_parse_slt_html(pg_def.text)[0])
    assert len(def_rows) == 1
    assert {def_rows[0]["fn_l"], def_rows[0]["fn_r"]} == {"Ada", "ErpTarget"}

    con.execute("DELETE FROM scored_pairs WHERE source_dataset_l = 'cust' AND unique_id_l = '1'")
    _, pg_var = await _fetch_slt_page(client, {"record_id": "cust:1:bare:2", "queue_source": "bridge"})
    var_rows = _non_self_slt_rows(_parse_slt_html(pg_var.text)[0])
    assert len(var_rows) == 1
    assert {var_rows[0]["fn_l"], var_rows[0]["fn_r"]} == {"SrcCust", "NormBare"}

    rdir = temp_project_store.project_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "anchor_uid": ["1", "cust:1"],
                "source_dataset_l": ["cust", "cust"],
                "unique_id_l": ["1", "1"],
                "source_dataset_r": ["other", "bare"],
                "unique_id_r": ["1", "2"],
                "match_weight": [9.9, 2.0],
            }
        ),
        rdir / "round_rr_ap_candidates.parquet",
    )
    _, pg_ap = await _fetch_slt_page(client, {"record_id": "cust:1", "round_id": "rr_ap", "queue_source": "bridge"})
    ap_rows = _non_self_slt_rows(_parse_slt_html(pg_ap.text)[0])
    assert ap_rows[0]["unique_id_r"] == "2" or ap_rows[0]["unique_id_l"] == "2"

    con.execute("DROP TABLE src_other")
    pq.write_table(
        pa.table({"anchor_uid": ["1"], "unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [3.0]}),
        rdir / "round_rr_ss_candidates.parquet",
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "cust", "table": "raw_custom"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    _, pg_ss = await _fetch_slt_page(client, {"record_id": "cust:1", "round_id": "rr_ss", "queue_source": "bridge"})
    ss_rows = _non_self_slt_rows(_parse_slt_html(pg_ss.text)[0])
    assert len(ss_rows) == 1
    assert ss_rows[0]["fn_l"] == "Ada"


@pytest.mark.asyncio
async def test_review_tickets_remaining_boundary_survivors(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Kill remaining boundary mutants in hydration and candidates (alpha/zeta bounds, anchor-only col, single-source bridge, default-src bridge)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_alpha (unique_id VARCHAR, fn VARCHAR); "
        "INSERT INTO src_alpha VALUES ('1','AlphaOne'),('2','AlphaTwo'),('9','AlphaNine'),('alpha:4','AlphaFour'),('alpha:bar','AlphaBar')"
    )
    con.execute(
        "CREATE TABLE src_zeta (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_zeta VALUES ('3','ZetaThree'),('9','ZetaNine')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES "
        "('src_alpha','alpha:1','DEFAULT','2',5.0),('zeta','3','alpha','1',7.2),('alpha','3','alpha','9',9.9),('alpha','5','zeta','9',9.9),('alpha','4','zeta','9',6.5)"
    )
    con.execute(
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO clusters_v1 VALUES ('cz','3','zeta'),('cz','1','alpha'),('cz','9','zeta'),('ca','3','alpha'),('ca','9','alpha'),('cn','zeta:3','alpha'),('cn','1','alpha')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "alpha"}, {"name": "zeta"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="hz", applied=True))
        s.add(Job(id="j_z", kind="incremental", status="completed"))
        s.flush()
        s.add_all(
            [
                BridgeResolution(
                    id="br_00",
                    incremental_job_id="j_z",
                    uid="3",
                    src="zeta",
                    candidate_cluster_ids_json=["ca"],
                    status="completed",
                ),
                BridgeResolution(
                    id="br_01",
                    incremental_job_id="j_z",
                    uid="3",
                    src="zeta",
                    candidate_cluster_ids_json=["ca"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_z",
                    incremental_job_id="j_z",
                    uid="zeta:3",
                    src="zeta",
                    candidate_cluster_ids_json=["cz"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_a",
                    incremental_job_id="j_z",
                    uid="3",
                    src="alpha",
                    candidate_cluster_ids_json=["ca"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_nstrip",
                    incremental_job_id="j_z",
                    uid="zeta:3",
                    src="alpha",
                    candidate_cluster_ids_json=["cn"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_d",
                    incremental_job_id="j_z",
                    uid="5",
                    src="default",
                    candidate_cluster_ids_json=["cz"],
                    status="pending",
                ),
            ]
        )
        s.commit()

    _, pg_az = await _fetch_slt_page(client, {"record_id": "alpha:1:default:2"})
    az_row = _non_self_slt_rows(_parse_slt_html(pg_az.text)[0])[0]
    assert {az_row["fn_l"], az_row["fn_r"]} == {"AlphaOne", "AlphaTwo"}

    _, pg_bz = await _fetch_slt_page(client, {"bridge_id": "br_z", "record_id": "zeta:3", "queue_source": "bridge"})
    bz_rows = _non_self_slt_rows(_parse_slt_html(pg_bz.text)[0])
    assert len(bz_rows) == 1
    assert {bz_rows[0]["fn_l"], bz_rows[0]["fn_r"]} == {"ZetaThree", "AlphaOne"}

    _, pg_ba = await _fetch_slt_page(client, {"bridge_id": "br_a", "queue_source": "bridge"})
    ba_rows = _non_self_slt_rows(_parse_slt_html(pg_ba.text)[0])
    assert len(ba_rows) == 1
    assert {ba_rows[0]["fn_l"], ba_rows[0]["fn_r"]} == {"ZetaThree", "AlphaNine"}

    _, pg_ns = await _fetch_slt_page(client, {"bridge_id": "br_nstrip", "queue_source": "bridge"})
    assert len(_non_self_slt_rows(_parse_slt_html(pg_ns.text)[0])) == 1

    _, pg_bd = await _fetch_slt_page(client, {"bridge_id": "br_d", "queue_source": "bridge"})
    bd_rows = _non_self_slt_rows(_parse_slt_html(pg_bd.text)[0])
    assert {bd_rows[0]["fn_l"], bd_rows[0]["fn_r"]} == {"", "ZetaNine"}

    _, pg_a4 = await _fetch_slt_page(client, {"record_id": "alpha:4:zeta:9"})
    a4_row = _non_self_slt_rows(_parse_slt_html(pg_a4.text)[0])[0]
    assert {a4_row["fn_l"], a4_row["fn_r"]} == {"AlphaFour", "ZetaNine"}

    _, pg_nosplit = await _fetch_slt_page(client, {"record_id": "u1:a:u2:b", "queue_source": "bridge"})
    ns_row = _non_self_slt_rows(_parse_slt_html(pg_nosplit.text)[0])[0]
    assert {ns_row["unique_id_l"], ns_row["unique_id_r"]} == {"a", "b"}

    rdir = temp_project_store.project_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "anchor_uid": ["alpha:1", "alpha:1", "alpha:1"],
                "source_dataset_l": ["alpha", "zeta", "default"],
                "unique_id_l": ["0", "1", "1"],
                "source_dataset_r": ["zeta", "zeta", "zeta"],
                "unique_id_r": ["9", "9", "99"],
                "match_weight": [99.0, 98.0, 5.0],
            }
        ),
        rdir / "round_rr_anc_only_candidates.parquet",
    )
    _, pg_ao = await _fetch_slt_page(client, {"record_id": "alpha:1", "round_id": "rr_anc_only"})
    ao_rows = _non_self_slt_rows(_parse_slt_html(pg_ao.text)[0])
    assert len(ao_rows) == 1
    assert "99" in {ao_rows[0]["unique_id_l"], ao_rows[0]["unique_id_r"]}

    _, pg_def_anc = await _fetch_slt_page(client, {"record_id": "default:1", "round_id": "rr_anc_only"})
    assert len(_non_self_slt_rows(_parse_slt_html(pg_def_anc.text)[0])) == 1

    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["alpha"],
                "unique_id_l": ["alpha:bar"],
                "source_dataset_r": ["alpha"],
                "unique_id_r": ["1"],
                "match_weight": [4.0],
            }
        ),
        rdir / "round_rr_kuid_candidates.parquet",
    )
    _, pg_ku = await _fetch_slt_page(client, {"record_id": "alpha:bar", "round_id": "rr_kuid"})
    ku_row = _non_self_slt_rows(_parse_slt_html(pg_ku.text)[0])[0]
    assert {ku_row["fn_l"], ku_row["fn_r"]} == {"AlphaBar", "AlphaOne"}


@pytest.mark.asyncio
async def test_review_tickets_upper_id_col_and_z_uid(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify fallback_ucol ASCII-below-underscore override ('ID_COL') and ModelVersion uid > 'unique_id' ('z_uid')."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_upper (\"ID_COL\" VARCHAR, fn VARCHAR); INSERT INTO src_upper VALUES ('1','Up1'),('2','Up2')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (id_col_l VARCHAR, id_col_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',3.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "upper"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="hu",
                applied=True,
                settings_json={"unique_id_column_name": "z_uid", "comparisons": [_slt_exact_comp("fn")]},
            )
        )
        s.commit()
    _, pg_zu = await _fetch_slt_page(client, {"record_id": "1:2"})
    assert _parse_slt_html(pg_zu.text)[1]["unique_id_column_name"] == "z_uid"

    with temp_project_store.get_sqlite_session() as s:
        mv = s.get(ModelVersion, "v1")
        assert mv is not None
        mv.settings_json = {"unique_id_column_name": "unique_id", "comparisons": [_slt_exact_comp("fn")]}
        s.commit()
    _, pg_id = await _fetch_slt_page(client, {"record_id": "1:2"})
    assert _parse_slt_html(pg_id.text)[1]["unique_id_column_name"] == "ID_COL"

    con.execute("DROP TABLE src_upper; DROP TABLE scored_pairs")
    con.execute("CREATE TABLE src_a (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_a VALUES ('1','A1')")
    con.execute("CREATE TABLE src_b (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_b VALUES ('2','B2')")
    con.execute("CREATE TABLE src_c (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_c VALUES ('3','C3')")
    con.execute(
        "CREATE TABLE scored_pairs (src_l VARCHAR, unique_id_l VARCHAR, src_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('a','1','b','2',4.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "a"}, {"name": "b"}, {"name": "c"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    _, pg_3s = await _fetch_slt_page(client, {"record_id": "a:1:b:2"})
    recs_3s, set_3s = _parse_slt_html(pg_3s.text)
    assert set_3s["link_type"] == "link_and_dedupe"
    row_3s = _non_self_slt_rows(recs_3s)[0]
    assert {row_3s["fn_l"], row_3s["fn_r"]} == {"A1", "B2"}


@pytest.mark.asyncio
async def test_review_tickets_coordinator_anchor_variants_and_uid_bounds(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Kill candidates.py L64/L92/L100/L119/L125/L294/L297/L299/L316/L321 via anchor variants, uid bounds, and blank-uid seeding."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_crm (a_id VARCHAR, fn VARCHAR); INSERT INTO src_crm VALUES ('1','Crm1'),('crm:1','CrmPfx')"
    )
    con.execute(
        "CREATE TABLE src_alpha (a_id VARCHAR, fn VARCHAR); INSERT INTO src_alpha VALUES ('2','Alpha2'),('alpha:2','AlphaPfx')"
    )
    con.execute(
        "CREATE TABLE src_zeta (a_id VARCHAR, fn VARCHAR); INSERT INTO src_zeta VALUES ('1','Zeta1'),('2','Zeta2')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, a_id_l VARCHAR, source_dataset_r VARCHAR, a_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_crm','default:1','src_alpha','default:2',9.9),('src_crm','crm:1','src_alpha','alpha:2',3.3)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [
                {"name": "crm", "unique_id_col": "a_id"},
                {"name": "alpha", "unique_id_col": "a_id"},
                {"name": "zeta", "unique_id_col": "a_id"},
            ],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="h",
                applied=True,
                settings_json={"unique_id_column_name": "unique_id", "comparisons": [_slt_exact_comp("fn")]},
            )
        )
        s.commit()

    _, pg_aid = await _fetch_slt_page(client, {"record_id": "src_crm:1:src_alpha:2", "queue_source": "bridge"})
    recs_aid, set_aid = _parse_slt_html(pg_aid.text)
    assert set_aid["unique_id_column_name"] == "a_id"
    row_aid = _non_self_slt_rows(recs_aid, "a_id")[0]
    assert {row_aid["fn_l"], row_aid["fn_r"]} == {"CrmPfx", "AlphaPfx"}

    _, pg_3b = await _fetch_slt_page(client, {"record_id": "u1:a:u2:b", "queue_source": "bridge"})
    row_3b = _non_self_slt_rows(_parse_slt_html(pg_3b.text)[0], "a_id")[0]
    assert {row_3b["a_id_l"], row_3b["a_id_r"]} == {"a", "b"}

    rdir = temp_project_store.project_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "anchor_uid": ["default:1", "norm_crm:1", "crm:1"],
                "source_dataset_l": ["crm", "crm", "crm"],
                "a_id_l": ["1", "1", "1"],
                "source_dataset_r": ["alpha", "alpha", "alpha"],
                "a_id_r": ["99", "2", "3"],
                "match_weight": [9.9, 1.0, 0.5],
            }
        ),
        rdir / "round_rr_ap1_candidates.parquet",
    )
    _, pg_ap1 = await _fetch_slt_page(client, {"record_id": "src_crm:1", "round_id": "rr_ap1"})
    r_ap1 = _non_self_slt_rows(_parse_slt_html(pg_ap1.text)[0], "a_id")[0]
    assert "2" in {r_ap1["a_id_l"], r_ap1["a_id_r"]}

    pq.write_table(
        pa.table(
            {
                "anchor_uid": ["default:1", "crm:1"],
                "source_dataset_l": ["crm", "crm"],
                "a_id_l": ["1", "1"],
                "source_dataset_r": ["alpha", "alpha"],
                "a_id_r": ["99", "2"],
                "match_weight": [9.9, 1.0],
            }
        ),
        rdir / "round_rr_ap2_candidates.parquet",
    )
    _, pg_ap2 = await _fetch_slt_page(client, {"record_id": "norm_crm:1", "round_id": "rr_ap2"})
    r_ap2 = _non_self_slt_rows(_parse_slt_html(pg_ap2.text)[0], "a_id")[0]
    assert "2" in {r_ap2["a_id_l"], r_ap2["a_id_r"]}

    for src_nm, rid_nm in (("alpha", "rr_ba"), ("zeta", "rr_bz")):
        pq.write_table(
            pa.table(
                {
                    "anchor_uid": ["1", f"{src_nm}:1"],
                    "source_dataset_l": [src_nm, src_nm],
                    "a_id_l": ["1", "1"],
                    "source_dataset_r": ["crm", "crm"],
                    "a_id_r": ["99", "2"],
                    "match_weight": [9.0, 1.0],
                }
            ),
            rdir / f"round_{rid_nm}_candidates.parquet",
        )
        _, pg_b = await _fetch_slt_page(client, {"record_id": f"{src_nm}:1", "round_id": rid_nm})
        r_b = _non_self_slt_rows(_parse_slt_html(pg_b.text)[0], "a_id")[0]
        assert "2" in {r_b["a_id_l"], r_b["a_id_r"]}


@pytest.mark.asyncio
async def test_review_tickets_coordinator_z_uid_seed_blank_and_bridge_synthesis(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Kill candidates.py L64/L294/L297/L299/L316/L321 and hydration.py L180/L183/L185/L196."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_crm (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_crm VALUES ('1','C1'),('3','C3'),('5','C5')"
    )
    con.execute(
        "CREATE TABLE src_erp (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_erp VALUES ('2','E2'),('3','E3'),('4','E4')"
    )
    con.execute(
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); INSERT INTO clusters_v1 VALUES ('cb','2','erp'),('cb','4','erp'),('cb','3','crm'),('cb','3','zeta'),('cb','3','erp'),('cb','5',NULL)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "crm"}, {"name": "erp"}],
            "comparisons": [{"output_column_name": "fn", "comparison_levels": [{"sql_condition": "BAD SQL ((("}]}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="h",
                applied=True,
                settings_json={
                    "unique_id_column_name": "z_mv_uid",
                    "comparisons": [
                        {"output_column_name": "fn", "comparison_levels": [{"sql_condition": "BAD SQL ((("}]}
                    ],
                },
            )
        )
        s.add(Job(id="j_cb", kind="incremental", status="completed"))
        s.flush()
        s.add(
            BridgeResolution(
                id="br_cb",
                incremental_job_id="j_cb",
                uid="erp:3",
                src="erp",
                candidate_cluster_ids_json=["cb"],
                status="pending",
            )
        )
        s.commit()

    _, pg_cb = await _fetch_slt_page(client, {"bridge_id": "br_cb", "queue_source": "bridge"})
    cb_rows = _non_self_slt_rows(_parse_slt_html(pg_cb.text)[0], "z_mv_uid")
    assert len(cb_rows) == 5
    null_row = next(r for r in cb_rows if r["z_mv_uid_r"] == "5" or r["z_mv_uid_l"] == "5")
    assert null_row["source_dataset_r"] == "crm" or null_row["source_dataset_l"] == "crm"

    con.execute("DROP TABLE src_crm; DROP TABLE src_erp")
    con.execute("CREATE TABLE src_z (z_id VARCHAR, fn VARCHAR); INSERT INTO src_z VALUES ('1','Z1'),('2','Z2')")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "z", "unique_id_col": "z_id"}],
            "comparisons": [_slt_exact_comp("fn")],
        }
    )
    _, pg_zm = await _fetch_slt_page(client, {"record_id": "1:2", "queue_source": "bridge"})
    assert _parse_slt_html(pg_zm.text)[1]["unique_id_column_name"] == "z_mv_uid"
    _, pg_1b = await _fetch_slt_page(client, {"record_id": "u1:a:u2:b", "queue_source": "bridge"})
    r_1b = _non_self_slt_rows(_parse_slt_html(pg_1b.text)[0], "z_mv_uid")[0]
    assert {r_1b["z_mv_uid_l"], r_1b["z_mv_uid_r"]} == {"u1:a", "u2:b"}

    with temp_project_store.get_sqlite_session() as s:
        mv = s.get(ModelVersion, "v1")
        assert mv is not None
        mv.settings_json = {"unique_id_column_name": "unique_id", "comparisons": [_slt_exact_comp("fn")]}
        s.commit()
    _, pg_zid = await _fetch_slt_page(client, {"record_id": "1:2"})
    assert _parse_slt_html(pg_zid.text)[1]["unique_id_column_name"] == "z_id"

    con.execute("DROP TABLE src_z")
    con.execute(
        "CREATE TABLE scored_pairs (src_l VARCHAR, unique_id_l VARCHAR, src_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('default','p:q:r','default','s',3.5),('default','p:q:r','default','',9.9)"
    )
    _, pg_asym = await _fetch_slt_page(client, {"record_id": "p:q:r:s", "scores_visible": True})
    asym_rows = _non_self_slt_rows(_parse_slt_html(pg_asym.text)[0])
    assert len(asym_rows) == 1
    assert asym_rows[0]["match_weight"] == pytest.approx(3.5)
