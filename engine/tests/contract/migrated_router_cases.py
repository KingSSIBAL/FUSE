"""Extracted router fixture builders and pure helper scenarios migrated out of test_api_contract.py."""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import duckdb

from fused_engine.api.deps import (
    fetch_records_by_uids,
    get_optional_store,
    read_config_models,
    save_config_models,
    set_active_store,
)
from fused_engine.schemas import FuseBaseModel
from fused_engine.storage.models import Label, LabelSet, ModelVersion
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path


class SampleConfigModel(FuseBaseModel):
    uid: uuid.UUID
    timestamp: dt.datetime


def seed_canary_duckdb_tables(store: ProjectStore) -> None:
    """Populate norm_canary and duplicate-prefix tables for SQL sandbox and schema resolution tests."""
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_canary (unique_id INT, surname VARCHAR, city VARCHAR)")
        con.execute(
            "INSERT INTO norm_canary VALUES (1, 'Smith', 'London'), (2, 'Smith', 'Paris'), (3, 'Walker', 'London')"
        )
        con.execute("CREATE TABLE dup_t (a VARCHAR)")
        con.execute("CREATE TABLE src_dup_t (b INT)")


def seed_link_only_two_source_project(store: ProjectStore) -> None:
    """Configure a two-source link_only project with ModelVersion v_lo and scored_pairs."""
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE src_a (unique_id VARCHAR, fn VARCHAR, source_dataset VARCHAR)")
        con.execute("INSERT INTO src_a VALUES ('1', 'John', 'src_a'), ('2', 'Jane', 'src_a')")
        con.execute("CREATE TABLE src_b (unique_id VARCHAR, fn VARCHAR, source_dataset VARCHAR)")
        con.execute("INSERT INTO src_b VALUES ('1', 'John', 'src_b'), ('2', 'Janet', 'src_b')")
        con.execute(
            "CREATE TABLE scored_pairs AS SELECT 'src_a' AS source_dataset_l, '1' AS unique_id_l, 'src_b' AS source_dataset_r, '1' AS unique_id_r, 4.5 AS match_weight, 0.9 AS match_probability"
        )
    null_lvl = {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True, "label_for_charts": "N"}
    exact_lvl = {"sql_condition": '"fn_l" = "fn_r"', "label_for_charts": "E", "tf_adjustment_column": "fn"}
    else_lvl = {"sql_condition": "ELSE", "label_for_charts": "O"}
    comparison = {
        "output_column_name": "fn",
        "column_name": "fn",
        "term_frequency_adjustments": True,
        "comparison_levels": [null_lvl, exact_lvl, else_lvl],
    }
    settings_json = {
        "link_type": "link_only",
        "unique_id_column_name": "unique_id",
        "comparisons": [comparison],
        "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
    }
    base_cfg = store.read_config()
    store.write_config(
        {
            **base_cfg,
            "link_type": "link_only",
            "link_mode": "link_and_dedupe",
            "input_tables": {"src_a": "src_a", "src_b": "src_b"},
            "sources": [{"name": "src_a", "truth_col": "fn"}, {"name": "src_b", "truth_col": "fn"}],
        }
    )
    with store.get_sqlite_session() as session:
        session.add(
            ModelVersion(version="v_lo", kind="em", blocking_hash="h", applied=True, settings_json=settings_json)
        )
        session.commit()


def verify_deps_config_models_and_none_uids(tmp_path: Path) -> None:
    """Pure unit scenario (candidate for @s3-py-split): config model JSON serialization and None UID guard."""
    store = ProjectStore(tmp_path / "deps_unit_store")
    try:
        store.initialize_layout("deps_proj")
        cfg = store.read_config()
        cfg["bad_int"] = 123
        cfg["bad_str"] = "malformed_string"
        store.write_config(cfg)
        assert read_config_models(store, "bad_int", FuseBaseModel) == []
        assert read_config_models(store, "bad_str", FuseBaseModel) == []

        sample_uid = uuid.uuid4()
        sample_ts = dt.datetime(2026, 1, 1, 12, 0, 0, tzinfo=dt.UTC)
        save_config_models(store, "samples", [SampleConfigModel(uid=sample_uid, timestamp=sample_ts)])
        saved_cfg = store.read_config()
        assert saved_cfg["samples"] == [{"uid": str(sample_uid), "timestamp": "2026-01-01T12:00:00Z"}]
        loaded = read_config_models(store, "samples", SampleConfigModel)
        assert len(loaded) == 1
        assert loaded[0].uid == sample_uid

        with contextlib.closing(store.get_duckdb_cursor()) as con:
            con.execute("CREATE TABLE test_tbl (unique_id VARCHAR, val VARCHAR)")
            con.execute("INSERT INTO test_tbl VALUES ('1', 'alpha'), (NULL, 'null_val'), ('2', 'beta')")
            raw_uids: list[Any] = [None, "1", None]
            by_key, by_uid, _ = fetch_records_by_uids(con, {"t": "test_tbl"}, raw_uids)
            assert "None" not in by_uid
            assert ("t", "None") not in by_key
            assert "1" in by_uid
    finally:
        store.close()


def verify_fetch_records_explicit_cfg_and_aliases() -> None:
    """Pure unit scenario (candidate for @s3-py-split): explicit cfg resolution when active store is None."""
    prev_store = get_optional_store()
    set_active_store(None)
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE norm_people (id INT, person_ref VARCHAR, full_name VARCHAR)")
        con.execute("INSERT INTO norm_people VALUES (999, 'P-42', 'Ada Lovelace')")
        con.execute("CREATE TABLE src_extra (id INT, person_ref VARCHAR, label VARCHAR)")
        con.execute("INSERT INTO src_extra VALUES (999, 'E-7', 'Grace Hopper')")
        explicit_cfg: dict[str, Any] = {
            "sources": [
                {
                    "name": "people",
                    "alias": "people_alias",
                    "unique_id_col": "person_ref",
                    "columns": ["person_ref", "full_name"],
                }
            ]
        }
        by_key, by_uid, uid_col = fetch_records_by_uids(
            con, {"people_alias": "norm_people", "extra": "src_extra"}, ["P-42", "E-7"], cfg=explicit_cfg
        )
        assert uid_col == "person_ref"
        assert by_key[("people_alias", "P-42")]["full_name"] == "Ada Lovelace"
        assert by_uid["P-42"]["full_name"] == "Ada Lovelace"
        assert by_key[("extra", "E-7")]["label"] == "Grace Hopper"
    finally:
        con.close()
        set_active_store(prev_store)


def seed_isolated_label_sets(store: ProjectStore) -> None:
    """Seed one populated and one empty human LabelSet to verify empty label sets never leak global labels."""
    with store.get_sqlite_session() as session:
        session.add(LabelSet(id="ls_has_labels", name="LS With Labels", kind="human"))
        session.add(LabelSet(id="ls_empty", name="LS Empty", kind="human"))
        session.flush()
        session.add(
            Label(
                label_set_id="ls_has_labels",
                uid_l="1",
                uid_r="2",
                src_l="src_iso",
                src_r="src_iso",
                clerical_match_score=1.0,
                reviewer="human",
                queue_source="manual",
            )
        )
        session.commit()
