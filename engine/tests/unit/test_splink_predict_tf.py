"""Unit tests for Splink Layer predict/pool adapters, term-frequency caching/registration, clustering, and truth metrics."""

from __future__ import annotations

import gc
import json
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
from splink import DuckDBAPI, Linker, SettingsCreator, block_on

from fused_engine import review
from fused_engine.splink_layer import cluster, predict, slt_scoring, training
from fused_engine.splink_layer import tf as splink_tf
from fused_engine.sqlutil import sql_str, table_exists

if TYPE_CHECKING:
    from pathlib import Path


def _pw_metrics(
    con: duckdb.DuckDBPyConnection, scored_table: str, truth_table: str, uid_col: str, clean_truth_sql: str, **kw: Any
) -> dict[str, float]:
    tw = kw.pop("threshold_weight", 0.0)
    recs = training.compute_splink_pairwise_truth_space(con, scored_table, truth_table, uid_col, clean_truth_sql, **kw)
    return training.extract_truth_space_metrics_at_threshold(recs, threshold_weight=tw)


def test_v4_relation_registration_and_predict_adapters(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify V4 relation registration in create_splink_linker and chunked blocking/scoring adapters."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE people (unique_id INT, fn VARCHAR, sn VARCHAR, active BOOLEAN); "
        "INSERT INTO people VALUES (1,'Alice','Smith',true),(2,'Alice','Smith',false),(3,'Bob','Jones',true); "
        'CREATE TABLE "order" (unique_id INT, fn VARCHAR); INSERT INTO "order" VALUES (1,\'A\'); '
        'CREATE TABLE "tbl-hyphen" (unique_id INT, fn VARCHAR); INSERT INTO "tbl-hyphen" VALUES (1,\'A\');'
    )
    sc = SettingsCreator(
        link_type="dedupe_only",
        comparisons=[cl.ExactMatch("fn")],
        blocking_rules_to_generate_predictions=[block_on("fn")],
    )
    rel = con.sql("SELECT unique_id, fn FROM people WHERE active = true")

    # Act / Assert
    for idx, inp in enumerate([{"r": rel}, {"people": "people"}, {"order": "order"}, {"tbl-hyphen": "tbl-hyphen"}]):
        lnk = predict.create_splink_linker(con, cast("Any", inp), sc, tmp_path / f"l_{idx}")
        assert isinstance(lnk, Linker)

    with pytest.raises(ValueError, match="missing"):
        predict.create_splink_linker(con, {"evil": "people; DROP TABLE people; --"}, sc, tmp_path)

    lnk_p = predict.create_splink_linker(con, {"people": "people"}, sc, tmp_path / "p")
    c1 = predict.compute_blocked_pairs_for_chunk(lnk_p, (1, 1), (1, 1), tmp_path / "c1.parquet")
    s1 = predict.score_blocked_pairs_chunk(lnk_p, c1, tmp_path / "s1.parquet", threshold_match_weight=-20.0)
    s1_cols = set(con.read_parquet(str(s1)).columns)
    assert {"match_weight", "match_probability", "unique_id_l", "unique_id_r"} <= s1_cols
    assert {"fn_l", "fn_r", "gamma_fn", "bf_fn", "mw_fn"}.isdisjoint(s1_cols)


def test_compute_splink_graph_metrics_with_node_id_and_missing_probability(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify GRAPH-METRICS-HAIRBALL-NODE-ID-SPLINK-BINDER-CRASH: compute_splink_graph_metrics creates adapter views for node_id and computes match_probability."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE cl_node_id (cluster_id INT, node_id INT); INSERT INTO cl_node_id VALUES (1, 1), (1, 2), (2, 3); CREATE TABLE ed_node_id (node_id_l INT, node_id_r INT, match_weight DOUBLE); INSERT INTO ed_node_id VALUES (1, 2, 5.0);"
    )

    # Act
    cent, bridges, dens = cluster.compute_splink_graph_metrics(con, "cl_node_id", "ed_node_id")
    remaining = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fused_gm_%' OR table_name LIKE '__splink__%'"
        ).fetchall()
    ]

    # Assert
    assert 1 in dens
    assert cent[1] == 1.0
    assert cent[2] == 1.0
    assert bridges == [(1, 2)]
    assert remaining == []


def test_compute_splink_graph_metrics_multisource_compositing(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify multi-source compute_splink_graph_metrics composites source_dataset + unique_id and gates hairballs by distinct composite nodes."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ms_cl (cluster_id VARCHAR, unique_id INT, source_dataset VARCHAR); "
        "INSERT INTO ms_cl VALUES ('c1', 1, 's1'), ('c1', 1, 's2'); "
        "CREATE TABLE ms_ed (unique_id_l INT, unique_id_r INT, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO ms_ed VALUES (1, 1, 's1', 's2', 5.0);"
    )
    con.execute(
        "CREATE TABLE hb_ms_cl AS SELECT 'hb' AS cluster_id, i::INT AS unique_id, 's1' AS source_dataset FROM range(1, 301) t(i) "
        "UNION ALL SELECT 'hb', i::INT, 's2' FROM range(1, 301) t(i); "
        "CREATE TABLE hb_ms_ed AS SELECT 1::INT AS unique_id_l, 1::INT AS unique_id_r, 's1' AS source_dataset_l, 's2' AS source_dataset_r;"
    )

    # Act
    cent, bridges, dens = cluster.compute_splink_graph_metrics(con, "ms_cl", "ms_ed")
    hb_cent, hb_bridges, hb_dens = cluster.compute_splink_graph_metrics(con, "hb_ms_cl", "hb_ms_ed")

    # Assert
    assert dens["c1"] == 1.0
    assert cent["s1:1"] == 1.0
    assert cent["s2:1"] == 1.0
    assert bridges == [("s1:1", "s2:1")]
    assert "hb" in hb_dens
    assert hb_cent == {}
    assert hb_bridges == []


def test_custom_unique_id_pool_flip_histogram_and_truth_metrics(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify score_pool_pairs, compute_pool_flip_rate, histogram, and pairwise truth metrics work with custom unique_id_column_name."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE people_cid (person_id INT, fn VARCHAR, cluster INT); INSERT INTO people_cid VALUES (10, 'Alice', 1), (20, 'Alice', 1), (30, 'Bob', 2);"
    )
    cfg = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "person_id",
        "comparisons": [cl.ExactMatch("fn")],
        "blocking_rules_to_generate_predictions": ["l.fn = r.fn"],
    }
    lnk = predict.create_splink_linker(con, "people_cid", cfg, tmp_path / "cid_lnk", validate_settings=False)
    con.execute(
        "CREATE TABLE raw_pool_cid (person_id_l INT, person_id_r INT); INSERT INTO raw_pool_cid VALUES (10, 20);"
    )
    p_prev = tmp_path / "flip_prev.parquet"
    p_curr = tmp_path / "flip_curr.parquet"
    con.execute(
        f"COPY (SELECT 10 AS person_id_l, 20 AS person_id_r, 1.5::DOUBLE AS match_weight) TO '{p_prev.as_posix()}' (FORMAT PARQUET)"
    )
    con.execute(
        f"COPY (SELECT 10 AS person_id_l, 20 AS person_id_r, -1.5::DOUBLE AS match_weight) TO '{p_curr.as_posix()}' (FORMAT PARQUET)"
    )
    con.execute(
        "CREATE TABLE scored_cid (person_id_l INT, person_id_r INT, match_weight DOUBLE); INSERT INTO scored_cid VALUES (10, 20, 4.0), (20, 30, -3.0);"
    )

    # Act
    pool_out = predict.score_pool_pairs(lnk, "raw_pool_cid", tmp_path / "pool_cid.parquet", threshold_match_weight=None)
    pool_cols = set(con.read_parquet(str(pool_out)).columns)
    sampled = review.sample_review_batch_cte(con, pool_out, batch_size=5, threshold_weight=0.0, seed=42)
    flips, rate = predict.compute_pool_flip_rate(con, p_prev, p_curr, threshold_weight=0.0)
    hist = training.generate_splink_match_weights_histogram(con, "scored_cid")
    metrics = _pw_metrics(
        con, "scored_cid", "people_cid", "person_id", "CAST(cluster AS VARCHAR)", threshold_weight=0.0
    )

    # Assert
    assert {
        "person_id_l",
        "person_id_r",
        "unique_id_l",
        "unique_id_r",
        "pair_id",
        "source_dataset_l",
        "source_dataset_r",
        "match_weight",
    } <= pool_cols
    assert {"fn_l", "fn_r", "gamma_fn", "bf_fn", "mw_fn"}.isdisjoint(pool_cols)
    assert {str(r["unique_id"]) for r in sampled} == {"10", "20"}
    assert flips == 1
    assert rate == pytest.approx(1.0)
    assert len(hist) > 0
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)


def test_asymmetric_multisource_score_pairs_wide_and_waterfall_with_tf(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify score_pairs_wide and score_pair_waterfall_from_settings pad asymmetric dicts and temp views for TF."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE asym_l (unique_id INT, fn VARCHAR, email VARCHAR); INSERT INTO asym_l VALUES (1, 'Alice', 'a@x'); CREATE TABLE asym_r (unique_id INT, fn VARCHAR, phone VARCHAR); INSERT INTO asym_r VALUES (2, 'Alice', '555');"
    )
    cfg: dict[str, Any] = {
        "link_type": "link_only",
        "comparisons": [
            {
                "output_column_name": "fn",
                "comparison_levels": [
                    {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"fn_l" = "fn_r"', "tf_adjustment_column": "fn"},
                    {"sql_condition": "ELSE"},
                ],
            },
            {
                "output_column_name": "email",
                "comparison_levels": [
                    {"sql_condition": '"email_l" IS NULL OR "email_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"email_l" = "email_r"', "tf_adjustment_column": "email"},
                    {"sql_condition": "ELSE"},
                ],
            },
            {
                "output_column_name": "phone",
                "comparison_levels": [
                    {"sql_condition": '"phone_l" IS NULL OR "phone_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"phone_l" = "phone_r"', "tf_adjustment_column": "phone"},
                    {"sql_condition": "ELSE"},
                ],
            },
        ],
    }
    rec_l = {"unique_id": 1, "fn": "Alice", "email": "a@x", "source_dataset": "asym_l"}
    rec_r = {"unique_id": 2, "fn": "Alice", "phone": "555", "source_dataset": "asym_r"}
    it = {"asym_l": "asym_l", "asym_r": "asym_r"}

    # Act
    wide = slt_scoring.score_pairs_wide(con, cfg, tmp_path / "asym_sw", [(rec_l, rec_r)], input_tables=it)
    wf = slt_scoring.score_pair_waterfall_from_settings(con, cfg, tmp_path / "asym_wf", rec_l, rec_r, input_tables=it)
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_fuse_wide_v_%' OR table_name LIKE '_fuse_dummy_wide_%'"
        ).fetchall()
    ]

    # Assert
    assert len(wide) == 1
    assert isinstance(wide[0].get("match_weight"), float)
    assert isinstance(wide[0].get("match_probability"), float)
    assert 0.0 < wide[0]["match_probability"] < 1.0
    assert wide[0].get("gamma_fn") == 1
    assert wide[0].get("gamma_email") == -1
    assert wide[0].get("gamma_phone") == -1
    assert isinstance(wf, dict)
    assert "layer" in wf or "encoding" in wf
    assert leaked == []


def test_cluster_multisource_colon_uid_no_prefix_collision(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify colon-containing UIDs across sources are qualified via qualify_uid_sql without colliding in SBL, hairball filter, or graph metrics."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE col_nodes (unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO col_nodes VALUES ('urn:1', 'src_a'), ('urn:1', 'src_b'), ('b:b_id', 'src_a'), ('b_id', 'src_b'); "
        "CREATE TABLE col_edges (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO col_edges VALUES ('urn:1', 'src_a', 'urn:1', 'src_b', 6.0);"
    )
    con.execute(
        "CREATE TABLE col_cl (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO col_cl VALUES ('c1', 'urn:1', 'src_a'), ('c1', 'urn:1', 'src_b'), ('c2', 'b:b_id', 'src_a'), ('c2', 'b_id', 'src_b'); "
        "CREATE TABLE col_ed (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO col_ed VALUES ('urn:1', 'src_a', 'urn:1', 'src_b', 6.0), ('b:b_id', 'src_a', 'b_id', 'src_b', 6.0);"
    )

    # Act
    cluster.cluster_single_best_links_standalone(con, "col_nodes", "col_edges", "col_sbl_out")
    sbl_rows = {
        (str(u), str(s)): str(c)
        for c, u, s in con.execute("SELECT cluster_id, unique_id, source_dataset FROM col_sbl_out").fetchall()
    }
    cent, bridges, dens = cluster.compute_splink_graph_metrics(con, "col_cl", "col_ed")

    # Assert
    assert sbl_rows[("urn:1", "src_a")] == sbl_rows[("urn:1", "src_b")]
    assert sbl_rows[("b:b_id", "src_a")] != sbl_rows[("b_id", "src_b")]
    assert len({sbl_rows[("urn:1", "src_a")], sbl_rows[("b:b_id", "src_a")], sbl_rows[("b_id", "src_b")]}) == 3
    assert set(cent) == {"a:urn:1", "b:urn:1", "a:b:b_id", "b:b_id"}
    assert bridges == [("a:b:b_id", "b:b_id"), ("a:urn:1", "b:urn:1")]
    assert dens["c1"] == 1.0
    assert dens["c2"] == 1.0


def test_score_pairs_wide_and_waterfall_distinct_uids_and_cfg(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify score_pairs_wide and score_pair_waterfall_from_settings thread cfg, preserve aliases, resolve per-source UIDs, and handle numeric uc."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE sw_tl (left_pk INT, fn VARCHAR); INSERT INTO sw_tl VALUES (1, 'Alice'), (2, 'Alice'), (3, 'Bob'); CREATE TABLE sw_tr (right_pk VARCHAR, fn VARCHAR); INSERT INTO sw_tr VALUES ('r1', 'Alice'), ('r2', 'Bob');"
    )
    project_cfg: dict[str, Any] = {
        "link_mode": "link_only",
        "sources": [
            {"name": "left_alias", "unique_id_col": "left_pk"},
            {"name": "right_alias", "unique_id_col": "right_pk"},
        ],
    }
    fn_comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {
                "sql_condition": '"fn_l" = "fn_r"',
                "m_probability": 0.9,
                "u_probability": 0.1,
                "tf_adjustment_column": "fn",
            },
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    link_settings: dict[str, Any] = {
        "link_type": "link_only",
        "unique_id_column_name": "left_pk",
        "comparisons": [fn_comp],
    }
    pairs = [
        (
            {"left_pk": 1, "fn": "Alice", "source_dataset": "left_alias"},
            {"right_pk": "r1", "fn": "Alice", "source_dataset": "right_alias"},
        ),
        (
            {"left_pk": 3, "fn": "Bob", "source_dataset": "left_alias"},
            {"right_pk": "r2", "fn": "Bob", "source_dataset": "right_alias"},
        ),
    ]
    dedupe_settings: dict[str, Any] = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "left_pk",
        "comparisons": [fn_comp],
    }

    # Act
    wide = slt_scoring.score_pairs_wide(
        con,
        link_settings,
        tmp_path / "dist_sw",
        pairs,
        input_tables={"left_alias": "sw_tl", "right_alias": "sw_tr"},
        cfg=project_cfg,
    )
    wf = slt_scoring.score_pair_waterfall_from_settings(
        con,
        link_settings,
        tmp_path / "dist_wf",
        pairs[0][0],
        pairs[0][1],
        input_tables={"left_alias": "sw_tl", "right_alias": "sw_tr"},
        cfg=project_cfg,
    )
    num_wide = slt_scoring.score_pairs_wide(
        con,
        dedupe_settings,
        tmp_path / "num_sw",
        [
            ({"left_pk": 1, "fn": "Alice"}, {"left_pk": 2, "fn": "Alice"}),
            ({"left_pk": 1, "fn": "Alice"}, {"left_pk": 3, "fn": "Bob"}),
        ],
        input_tables={"sw_tl": "sw_tl"},
    )

    # Assert
    assert [(r["left_pk_l"], r["left_pk_r"]) for r in wide] == [(1, "r1"), (3, "r2")]
    assert wide[0].get("tf_fn_l") == pytest.approx(0.6)
    assert wide[1].get("tf_fn_l") == pytest.approx(0.4)
    assert isinstance(wf, dict)
    assert "layer" in wf
    assert [(r["left_pk_l"], r["left_pk_r"]) for r in num_wide] == [(1, 2), (1, 3)]
    assert num_wide[0]["match_weight"] > num_wide[1]["match_weight"]


def test_create_splink_linker_strips_fuse_keys_and_propagates_compile_errors(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify F-120: create_splink_linker strips __fuse_* keys via compile_settings and propagates compile errors instead of swallowing."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE fk_tbl (unique_id INT, fn VARCHAR); INSERT INTO fk_tbl VALUES (1, 'Alice');")
    raw_settings: dict[str, Any] = {
        "link_type": "dedupe_only",
        "comparisons": [],
        "__fuse_splink_version": "5.0.0",
        "__fuse_extra": True,
    }

    # Act
    lnk = predict.create_splink_linker(
        con, {"fk_tbl": "fk_tbl"}, raw_settings, tmp_path / "fk_dir", validate_settings=False
    )

    # Assert
    settings_obj: Any = lnk._settings_obj
    as_dict = settings_obj.as_dict()
    assert not any(str(k).startswith("__fuse_") for k in as_dict)
    assert "__fuse_splink_version" in raw_settings
    with (
        patch.object(predict, "compile_settings", side_effect=ValueError("uncompilable")),
        pytest.raises(ValueError, match="uncompilable"),
    ):
        predict.create_splink_linker(
            con, {"fk_tbl": "fk_tbl"}, raw_settings, tmp_path / "fk_err", validate_settings=False
        )
    for bad_uid in ("bad-id", "record id", "123id"):
        with pytest.raises(ValueError, match="not a valid identifier"):
            predict.create_splink_linker(
                con,
                {"fk_tbl": "fk_tbl"},
                {"link_type": "dedupe_only", "unique_id_column_name": bad_uid, "comparisons": []},
                tmp_path / "fk_uid",
                validate_settings=False,
            )


def test_compute_pairwise_truth_metrics_qualified_uids_and_link_only_filter(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify compute_splink_pairwise_truth_space handles already-qualified UIDs and filters intra-source pairs in link_only."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE qt_truth (unique_id VARCHAR, source_dataset VARCHAR, cluster INT); "
        "INSERT INTO qt_truth VALUES ('a:1', 'src_a', 1), ('b:1', 'src_b', 1); "
        "CREATE TABLE qt_scored (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO qt_scored VALUES ('a:1', 'src_a', 'b:1', 'src_b', 5.0);"
        "CREATE TABLE lo_truth (unique_id INT, source_dataset VARCHAR, cluster INT); "
        "INSERT INTO lo_truth VALUES (1, 'lt_a', 1), (2, 'lt_a', 1), (10, 'lt_b', 1), (20, 'lt_b', 2); "
        "CREATE TABLE lo_scored (unique_id_l INT, source_dataset_l VARCHAR, unique_id_r INT, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO lo_scored VALUES (1, 'lt_a', 10, 'lt_b', 5.0), (1, 'lt_a', 2, 'lt_a', 5.0);"
    )

    # Act
    m_qual = _pw_metrics(con, "qt_scored", "qt_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="link_only")
    m_lo = _pw_metrics(con, "lo_scored", "lo_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="link_only")
    m_link = _pw_metrics(con, "lo_scored", "lo_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="link")

    # Assert
    assert m_qual["precision"] == pytest.approx(1.0)
    assert m_qual["recall"] == pytest.approx(1.0)
    assert m_qual["f1"] == pytest.approx(1.0)
    assert m_lo["precision"] == pytest.approx(1.0)
    assert m_lo["recall"] == pytest.approx(0.5)
    assert m_link["precision"] == pytest.approx(1.0)
    assert m_link["recall"] == pytest.approx(0.5)


def test_compute_pairwise_truth_metrics_dedupe_only_on_multisource(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify dedupe/dedupe_only evaluates intra-source pairs and filters cross-source pairs on multi-source truth tables."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE dm_truth (unique_id INT, source_dataset VARCHAR, cluster INT); "
        "INSERT INTO dm_truth VALUES (1, 'src_a', 1), (2, 'src_a', 1), (3, 'src_a', 2), (10, 'src_b', 1), (20, 'src_b', 3); "
        "CREATE TABLE dm_scored (unique_id_l INT, source_dataset_l VARCHAR, unique_id_r INT, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO dm_scored VALUES (1, 'src_a', 2, 'src_a', 5.0), (1, 'src_a', 10, 'src_b', 5.0);"
    )

    # Act
    m_do = _pw_metrics(con, "dm_scored", "dm_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="dedupe_only")
    m_d = _pw_metrics(con, "dm_scored", "dm_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="dedupe")

    # Assert
    for m in (m_do, m_d):
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)
        assert m["f1"] == pytest.approx(1.0)


def test_compute_pairwise_truth_metrics_single_source_qualified_and_mixed_prefix(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify 1-source _fuse_multi_truth qualifies bare UIDs, respects link_only, and groups mixed src_ prefixes by canonical source."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE s1_truth (source_dataset VARCHAR, unique_id VARCHAR, cluster INT); "
        "INSERT INTO s1_truth VALUES ('a', '1', 1), ('a', '2', 1), ('a', '3', 2); "
        "CREATE TABLE s1_scored (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO s1_scored VALUES ('a:1', 'a', 'a:2', 'a', 5.0), ('a:1', 'a', 'b:1', 'b', 5.0); "
        "CREATE TABLE mp_truth (source_dataset VARCHAR, unique_id VARCHAR, cluster INT); "
        "INSERT INTO mp_truth VALUES ('src_a', '1', 1), ('a', '2', 1), ('src_a', '3', 2), ('a', '4', 3); "
        "CREATE TABLE mp_scored (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO mp_scored VALUES ('1', 'src_a', '2', 'a', 5.0), ('3', 'src_a', '4', 'a', 5.0);"
    )

    # Act
    m_def = _pw_metrics(con, "s1_scored", "s1_truth", "unique_id", "CAST(cluster AS VARCHAR)")
    m_ld = _pw_metrics(
        con, "s1_scored", "s1_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="link_and_dedupe"
    )
    m_de = _pw_metrics(con, "s1_scored", "s1_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="dedupe_only")
    m_lo = _pw_metrics(con, "s1_scored", "s1_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="link_only")
    m_mp_def = _pw_metrics(con, "mp_scored", "mp_truth", "unique_id", "CAST(cluster AS VARCHAR)")
    m_mp_de = _pw_metrics(
        con, "mp_scored", "mp_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="dedupe_only"
    )

    # Assert
    for m in (m_def, m_ld, m_de):
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)
        assert m["f1"] == pytest.approx(1.0)
    assert m_lo["precision"] == pytest.approx(0.0)
    assert m_lo["recall"] == pytest.approx(0.0)
    assert m_lo["f1"] == pytest.approx(0.0)
    assert m_mp_def["precision"] == pytest.approx(0.5)
    assert m_mp_def["recall"] == pytest.approx(1.0)
    assert m_mp_de["precision"] == pytest.approx(0.5)
    assert m_mp_de["recall"] == pytest.approx(1.0)


def test_compute_pairwise_truth_metrics_case_insensitive_src_and_prefix_strip(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify truth/scored source_dataset matching ignores casing, whitespace, and SRC_/NORM_ prefixes."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ci_truth (unique_id VARCHAR, source_dataset VARCHAR, cluster INT); "
        "INSERT INTO ci_truth VALUES ('1', 'Sales_A', 1), ('Sales_A:2', 'NORM_Sales_A', 1), ('3', 'Sales_B', 1), ('4', 'SRC_Sales_B', 2); "
        "CREATE TABLE ci_scored (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO ci_scored VALUES ('1', 'sales_a', 'SRC_Sales_A:2', '  src_sales_a ', 5.0), ('1', 'sales_a', '3', 'SRC_Sales_B', 5.0);"
    )

    # Act
    m_all = _pw_metrics(
        con, "ci_scored", "ci_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="link_and_dedupe"
    )
    m_lo = _pw_metrics(con, "ci_scored", "ci_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="link_only")
    m_de = _pw_metrics(con, "ci_scored", "ci_truth", "unique_id", "CAST(cluster AS VARCHAR)", link_type="dedupe_only")

    # Assert
    assert m_all["precision"] == pytest.approx(1.0)
    assert m_all["recall"] == pytest.approx(2 / 3)
    assert m_lo["precision"] == pytest.approx(1.0)
    assert m_lo["recall"] == pytest.approx(0.5)
    assert m_lo["f1"] == pytest.approx(2 / 3)
    assert m_de["precision"] == pytest.approx(1.0)
    assert m_de["recall"] == pytest.approx(1.0)
    assert m_de["f1"] == pytest.approx(1.0)


def test_score_blocked_pairs_chunk_allows_none_threshold(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify score_blocked_pairs_chunk accepts threshold_match_weight=None for unthresholded scoring."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE p_none (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO p_none VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Jones');"
    )
    sc = SettingsCreator(
        link_type="dedupe_only",
        comparisons=[cl.ExactMatch("fn"), cl.ExactMatch("sn")],
        blocking_rules_to_generate_predictions=[block_on("fn")],
    )
    lnk = predict.create_splink_linker(con, {"p_none": "p_none"}, sc, tmp_path / "p_none_dir")
    chunk_pq = predict.compute_blocked_pairs_for_chunk(lnk, (1, 1), (1, 1), tmp_path / "chunk_none.parquet")

    # Act
    scored_pq = predict.score_blocked_pairs_chunk(
        lnk, chunk_pq, tmp_path / "scored_none.parquet", threshold_match_weight=None
    )
    rows = con.read_parquet(str(scored_pq)).fetchall()

    # Assert
    assert len(rows) == 1


def test_cluster_single_best_links_multi_round_chain_and_random_ties(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify cluster_single_best_links_standalone peels multi-round chains and breaks equal-weight ties with hash(u, v) in random mode."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE ch_n (unique_id INT); INSERT INTO ch_n VALUES (1), (2), (3), (4); "
        "CREATE TABLE ch_e (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
        "INSERT INTO ch_e VALUES (1, 2, 10.0), (2, 3, 5.0), (3, 4, 2.0); "
        "CREATE TABLE st_n (unique_id INT); INSERT INTO st_n SELECT range FROM range(1, 10); "
        "CREATE TABLE st_e (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO st_e SELECT 1, range, 5.0 FROM range(2, 10);"
    )
    best_row = con.execute(
        "SELECT range FROM range(2, 10) ORDER BY hash(1::INT, range::INT, 42) ASC, range ASC LIMIT 1"
    ).fetchone()
    assert best_row is not None
    expected_partner = int(best_row[0])

    # Act
    cluster.cluster_single_best_links_standalone(con, "ch_n", "ch_e", "ch_out")
    cluster.cluster_single_best_links_standalone(con, "st_n", "st_e", "st_low", ties_method="lowest_id")
    cluster.cluster_single_best_links_standalone(con, "st_n", "st_e", "st_rnd", ties_method="random")
    ch_map = dict(con.execute("SELECT unique_id, cluster_id FROM ch_out").fetchall())
    low_map = dict(con.execute("SELECT unique_id, cluster_id FROM st_low").fetchall())
    rnd_map = dict(con.execute("SELECT unique_id, cluster_id FROM st_rnd").fetchall())

    # Assert
    assert ch_map[1] == ch_map[2]
    assert ch_map[3] == ch_map[4]
    assert ch_map[1] != ch_map[3]
    assert [u for u, c in low_map.items() if c == low_map[1] and u != 1] == [2]
    assert expected_partner != 2
    assert [u for u, c in rnd_map.items() if c == rnd_map[1] and u != 1] == [expected_partner]


def test_tf_caching_compute_materialize_and_register(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify splink_layer.tf computes cache/tf_<col>.parquet, mounts views, and registers lookups on a Linker."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE tf_src (unique_id INT, city VARCHAR); INSERT INTO tf_src VALUES (1,'London'),(2,'London'),(3,'Paris'),(4,NULL);"
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    pq_path = cache_dir / "tf_city.parquet"
    cfg = SettingsCreator(
        link_type="dedupe_only", comparisons=[cl.ExactMatch("city").configure(term_frequency_adjustments=True)]
    ).create_settings_dict("duckdb")

    # Act
    view_name = splink_tf.compute_tf_table(con, "tf_src", "city", cache_dir=cache_dir)
    tf_rows = dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())
    linker = predict.create_splink_linker(con, {"tf_src": "tf_src"}, cfg, validate_settings=False)
    sdfs = splink_tf.materialize_tf_tables(con, linker, {"tf_src": "tf_src"}, cache_dir=cache_dir)

    # Assert
    assert view_name == "tf_city"
    assert pq_path.is_file()
    assert tf_rows["London"] == pytest.approx(2.0 / 3.0)
    assert tf_rows["Paris"] == pytest.approx(1.0 / 3.0)
    assert len(sdfs) == 1
    assert "__splink__df_tf_city" in linker._intermediate_table_cache

    con.execute("DROP VIEW tf_city")
    assert splink_tf.compute_tf_table(con, "tf_src", "city", cache_dir=cache_dir) == "tf_city"
    sdf_pq = splink_tf.register_term_frequency_lookup(linker, con, pq_path, "city")
    assert sdf_pq is not None

    con.execute("DROP VIEW tf_city")
    pq_path.unlink()
    assert splink_tf.compute_tf_table(con, "tf_src", "city", cache_dir=None) == "tf_city"
    assert not pq_path.exists()
    assert splink_tf.compute_tf_table(con, "tf_src", "city", cache_dir=cache_dir) == "tf_city"
    assert pq_path.is_file()
    assert splink_tf.compute_tf_table(con, "tf_src", "city", cache_dir=None, force=True) == "tf_city"


def test_wide_linker_registers_population_tf_without_leaking_temp_tables(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify _wide_linker registers population tf_<col> tables/views for 1-pair scoring and keeps con clean."""
    # Arrange
    con = ephemeral_duckdb_con
    rows_sql = ", ".join([*(f"({idx}, 'Bob')" for idx in range(1, 10)), "(10, 'Alice')"])
    con.execute(f"CREATE TABLE tf_pop_src (unique_id INT, fn VARCHAR); INSERT INTO tf_pop_src VALUES {rows_sql};")
    cfg = SettingsCreator(
        link_type="dedupe_only",
        probability_two_random_records_match=0.05,
        comparisons=[
            {
                "output_column_name": "fn",
                "comparison_levels": [
                    {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
                    {
                        "sql_condition": '"fn_l" = "fn_r"',
                        "m_probability": 0.9,
                        "u_probability": 0.1,
                        "tf_adjustment_column": "fn",
                        "tf_adjustment_weight": 1.0,
                    },
                    {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                ],
            }
        ],
    ).create_settings_dict("duckdb")
    pairs = [
        ({"unique_id": 10, "fn": "Alice"}, {"unique_id": 10, "fn": "Alice"}),
        ({"unique_id": 1, "fn": "Bob"}, {"unique_id": 2, "fn": "Bob"}),
    ]

    # Act / Assert
    wide_pop = slt_scoring.score_pairs_wide(
        con, cfg, tmp_path / "pop_sw", pairs, input_tables={"tf_pop_src": "tf_pop_src"}
    )
    assert wide_pop[0]["match_weight"] > wide_pop[1]["match_weight"] + 2.0
    assert not table_exists(con, "tf_fn")

    wf_alice = slt_scoring.score_pair_waterfall_from_settings(
        con,
        cfg,
        tmp_path / "wf_a",
        {"unique_id": 10, "fn": "Alice"},
        {"unique_id": 10, "fn": "Alice"},
        input_tables={"tf_pop_src": "tf_pop_src"},
    )
    wf_bob = slt_scoring.score_pair_waterfall_from_settings(
        con,
        cfg,
        tmp_path / "wf_b",
        {"unique_id": 1, "fn": "Bob"},
        {"unique_id": 2, "fn": "Bob"},
        input_tables={"tf_pop_src": "tf_pop_src"},
    )
    assert wf_alice["data"]["values"][-1]["log2_bayes_factor"] > wf_bob["data"]["values"][-1]["log2_bayes_factor"] + 2.0
    assert not table_exists(con, "tf_fn")

    con.execute(
        "CREATE VIEW tf_fn AS SELECT 'Alice' AS fn, 0.05::DOUBLE AS tf_fn UNION ALL SELECT 'Bob' AS fn, 0.95::DOUBLE AS tf_fn"
    )
    wide_hydrated = slt_scoring.score_pairs_wide(con, cfg, tmp_path / "hyd_sw", pairs)
    assert wide_hydrated[0]["match_weight"] > wide_hydrated[1]["match_weight"] + 3.0
    assert table_exists(con, "tf_fn")


def test_compute_pool_flip_rate_two_thresholds_eq6(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify compute_pool_flip_rate evaluates prev_threshold_weight against pool_prev and threshold_weight against pool_curr per Eq. (6)."""
    # Arrange
    con = ephemeral_duckdb_con
    p_prev = tmp_path / "eq6_prev.parquet"
    p_curr = tmp_path / "eq6_curr.parquet"
    con.execute(
        f"COPY (SELECT 1::UBIGINT AS pair_id, 1.0::DOUBLE AS match_weight UNION ALL SELECT 2::UBIGINT, -1.0::DOUBLE) TO '{p_prev.as_posix()}' (FORMAT PARQUET); "
        f"COPY (SELECT 1::UBIGINT AS pair_id, 1.0::DOUBLE AS match_weight UNION ALL SELECT 2::UBIGINT, -1.0::DOUBLE) TO '{p_curr.as_posix()}' (FORMAT PARQUET);"
    )

    # Act
    same_flips, same_rate = predict.compute_pool_flip_rate(con, p_prev, p_curr, threshold_weight=0.0)
    down_flips, down_rate = predict.compute_pool_flip_rate(
        con, p_prev, p_curr, threshold_weight=0.0, prev_threshold_weight=2.4
    )
    up_flips, up_rate = predict.compute_pool_flip_rate(
        con, p_prev, p_curr, threshold_weight=2.4, prev_threshold_weight=0.0
    )

    # Assert
    assert same_flips == 0
    assert same_rate == pytest.approx(0.0)
    assert down_flips == 1
    assert down_rate == pytest.approx(0.5)
    assert up_flips == 1
    assert up_rate == pytest.approx(0.5)


def test_cluster_single_best_links_three_sources_triangle_and_ties(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify cluster_single_best_links_standalone forms 3-record 1:1 clusters across 3+ sources instead of binary ['0', '1'] capping."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE s3_nodes (unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO s3_nodes VALUES ('1', 'A'), ('1', 'B'), ('1', 'C'), ('2', 'C'); "
        "CREATE TABLE s3_edges (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO s3_edges VALUES ('1', 'A', '1', 'B', 9.0), ('1', 'B', '1', 'C', 8.0), ('1', 'A', '1', 'C', 7.0), ('1', 'B', '2', 'C', 3.0); "
        "CREATE TABLE s3_qual_nodes (unique_id VARCHAR); "
        "INSERT INTO s3_qual_nodes VALUES ('A:1'), ('B:1'), ('C:1'), ('A:2'), ('B:2'), ('B:3'); "
        "CREATE TABLE s3_qual_edges (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO s3_qual_edges VALUES ('A:1', 'B:1', 5.0), ('B:1', 'C:1', 5.0), ('A:1', 'C:1', 5.0), ('A:2', 'B:2', 5.0), ('A:2', 'B:3', 5.0);"
    )

    # Act
    cluster.cluster_single_best_links_standalone(con, "s3_nodes", "s3_edges", "s3_out", ties_method="lowest_id")
    cluster.cluster_single_best_links_standalone(
        con, "s3_qual_nodes", "s3_qual_edges", "s3_drop_out", ties_method="drop"
    )
    s3_map = {
        (str(s), str(u)): str(c)
        for c, u, s in con.execute("SELECT cluster_id, unique_id, source_dataset FROM s3_out").fetchall()
    }
    drop_map = {str(u): str(c) for c, u in con.execute("SELECT cluster_id, unique_id FROM s3_drop_out").fetchall()}

    # Assert
    assert s3_map[("A", "1")] == s3_map[("B", "1")] == s3_map[("C", "1")]
    assert s3_map[("C", "2")] != s3_map[("A", "1")]
    assert drop_map["A:1"] == drop_map["B:1"] == drop_map["C:1"]
    assert len({drop_map["A:2"], drop_map["B:2"], drop_map["B:3"]}) == 3


def test_tf_cache_meta_fingerprint_invalidates_on_mode_switch_and_table_update(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify tf_<col>.meta.json invalidates stale cached TF Parquet across link_only <-> dedupe_only switches and norm_ updates (#22)."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE norm_crm (unique_id INT, sn VARCHAR); INSERT INTO norm_crm VALUES (1, 'Smith'), (2, 'UniqueA');"
    )
    con.execute(
        "CREATE TABLE norm_erp (unique_id INT, sn VARCHAR); INSERT INTO norm_erp SELECT i, 'Other' FROM range(1, 999) t(i);"
    )
    cache_dir = tmp_path / "tf_meta_cache"
    cache_dir.mkdir()

    # Act
    splink_tf.compute_tf_table(con, {"crm": "norm_crm", "erp": "norm_erp"}, "sn", cache_dir=cache_dir, force=False)
    tf_multi = dict(con.execute("SELECT sn, tf_sn FROM tf_sn").fetchall())
    pq_cols = [
        str(r[0])
        for r in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{(cache_dir / 'tf_sn.parquet').as_posix()}')"
        ).fetchall()
    ]

    splink_tf.compute_tf_table(con, {"crm": "norm_crm"}, "sn", cache_dir=cache_dir, force=False)
    tf_dedupe = dict(con.execute("SELECT sn, tf_sn FROM tf_sn").fetchall())

    con.execute("UPDATE norm_crm SET sn = 'Smith' WHERE unique_id = 2")
    splink_tf.compute_tf_table(con, {"crm": "norm_crm"}, "sn", cache_dir=cache_dir, force=False)
    tf_updated = dict(con.execute("SELECT sn, tf_sn FROM tf_sn").fetchall())

    # Assert
    assert (cache_dir / "tf_sn.meta.json").is_file()
    assert pq_cols == ["sn", "tf_sn"]
    assert tf_multi["Smith"] == pytest.approx(0.001)
    assert tf_dedupe["Smith"] == pytest.approx(0.5)
    assert tf_updated["Smith"] == pytest.approx(1.0)


def test_pairwise_truth_metrics_unrounded_boundary_dedup_and_native_colon_pks(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify exact unrounded threshold KPIs (#1), canonical pair dedup + self-pair exclusion (#9), and native colon PKs (#26-partA)."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE bnd_truth (unique_id INT, cluster INT); "
        "INSERT INTO bnd_truth VALUES (1, 10), (2, 20), (3, 30), (4, 30); "
        "CREATE TABLE bnd_scored (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
        "INSERT INTO bnd_scored VALUES (1, 2, -0.04), (3, 4, 5.0); "
        "CREATE TABLE dup_truth (unique_id INT, cluster VARCHAR); "
        "INSERT INTO dup_truth VALUES (1, 'c1'), (2, 'c1'), (3, 'c2'); "
        "CREATE TABLE dup_scored (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
        "INSERT INTO dup_scored VALUES (1, 2, 5.0), (2, 1, 4.0), (1, 1, 9.0), (2, 2, 9.0); "
        "CREATE TABLE col_pk_truth (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO col_pk_truth VALUES ('acct', 'acct:10', 'e1'), ('acct', '10', 'e2'), ('other', '1', 'e1'); "
        "CREATE TABLE col_pk_scored (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO col_pk_scored VALUES ('acct:10', 'acct', '1', 'other', 6.0);"
    )

    # Act
    m_bnd = _pw_metrics(
        con,
        "bnd_scored",
        "bnd_truth",
        "unique_id",
        "CAST(cluster AS VARCHAR)",
        threshold_weight=0.0,
        match_weight_round_to_nearest=None,
    )
    m_dup = _pw_metrics(con, "dup_scored", "dup_truth", "unique_id", "cluster", threshold_weight=0.0)
    m_col = _pw_metrics(
        con, "col_pk_scored", "col_pk_truth", "unique_id", "cluster", link_type="link_only", threshold_weight=0.0
    )

    # Assert
    assert m_bnd["precision"] == pytest.approx(1.0)
    assert m_bnd["recall"] == pytest.approx(1.0)
    assert m_bnd["f1"] == pytest.approx(1.0)
    assert m_dup["precision"] == pytest.approx(1.0)
    assert m_dup["recall"] == pytest.approx(1.0)
    assert m_dup["mcc"] == pytest.approx(1.0)
    assert m_col["precision"] == pytest.approx(1.0)
    assert m_col["recall"] == pytest.approx(1.0)
    assert m_col["f1"] == pytest.approx(1.0)
    assert m_col["pr_auc"] == pytest.approx(1.0)


def test_t5_04_create_splink_linker_cleans_up_views_on_failure(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify T5-04: create_splink_linker drops registered __splink__input_table_% views on partial failure or Linker validation failure."""
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE t5_good (unique_id INT, fn VARCHAR); INSERT INTO t5_good VALUES (1, 'Alice');")

    with pytest.raises(ValueError, match="missing_tbl"):
        predict.create_splink_linker(
            con,
            {"good": "t5_good", "bad": "missing_tbl"},
            {"link_type": "link_only", "comparisons": []},
            tmp_path / "fail_reg",
        )
    leaked_reg = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'"
        ).fetchall()
    ]
    assert leaked_reg == []

    with pytest.raises(ValueError, match="single input table"):
        predict.create_splink_linker(
            con,
            {"a": "t5_good", "b": "t5_good"},
            {"link_type": "dedupe_only", "comparisons": []},
            tmp_path / "fail_val",
            validate_settings=True,
        )
    leaked_val = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'"
        ).fetchall()
    ]
    assert leaked_val == []


def test_pa2_a5_01_and_pa2_a5_05_parquet_tf_zero_scan_and_weakref_eviction(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify PA2-A5-01 zero-scan Parquet metadata TF fingerprint & invalidation, and PA2-A5-05 WeakKeyDictionary GC eviction."""
    con = ephemeral_duckdb_con
    pq_file = tmp_path / "src_cities.parquet"
    pq.write_table(pa.table({"unique_id": [1, 2, 3], "city": ["Manila", "Manila", "Cebu"]}), pq_file)
    con.execute(f"CREATE VIEW src_cities AS SELECT unique_id, city FROM read_parquet({sql_str(pq_file)})")
    con.execute(
        "CREATE VIEW wide_cities AS SELECT unique_id, CAST(city AS VARCHAR) AS city, CAST(NULL AS VARCHAR) AS empty_col FROM src_cities"
    )
    cache_dir = tmp_path / "pq_tf_cache"
    cache_dir.mkdir()

    # Zero-scan check: _parquet_view_fingerprint resolves multi-hop Parquet views without touching DuckDB hash()
    view_sqls = splink_tf._load_view_sqls(con)
    fp_city = splink_tf._parquet_view_fingerprint("wide_cities", "city", view_sqls)
    fp_null = splink_tf._parquet_view_fingerprint("wide_cities", "empty_col", view_sqls)
    assert fp_city is not None
    assert fp_city[:2] == (3, 3)
    assert fp_null is not None
    assert fp_null[:2] == (0, 0)

    splink_tf.compute_tf_table(con, "wide_cities", "city", cache_dir=cache_dir)
    assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["Manila"] == pytest.approx(2.0 / 3.0)

    # Second call reuses cached TF without recomputing; overwriting Parquet file invalidates metadata signature
    assert splink_tf.compute_tf_table(con, "wide_cities", "city", cache_dir=cache_dir) == "tf_city"
    time.sleep(0.01)
    pq.write_table(pa.table({"unique_id": [1, 2, 3, 4], "city": ["Manila", "Cebu", "Cebu", "Cebu"]}), pq_file)
    splink_tf.compute_tf_table(con, "wide_cities", "city", cache_dir=cache_dir)
    assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["Cebu"] == pytest.approx(0.75)

    # PA2-A5-05: ephemeral connection entries in _INMEM_TF_SIGS auto-evict upon GC
    def _populate_ephemeral_tf() -> None:
        c_tmp = duckdb.connect(":memory:")
        c_tmp.execute("CREATE TABLE t (city VARCHAR); INSERT INTO t VALUES ('X'), ('Y');")
        splink_tf.compute_tf_table(c_tmp, "t", "city", cache_dir=None)
        assert c_tmp in splink_tf._INMEM_TF_SIGS
        c_tmp.close()

    gc.collect()
    before_keys = len(splink_tf._INMEM_TF_SIGS)
    _populate_ephemeral_tf()
    gc.collect()
    assert len(splink_tf._INMEM_TF_SIGS) == before_keys


def test_pa2_a5_07_canonical_pair_id_sql_symmetry_and_prefix_stripping(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify PA2-A5-07: canonical_pair_id_sql is symmetric, strips src_/norm_/input_ prefixes, and orders intra-source IDs canonically."""
    con = ephemeral_duckdb_con
    expr_ab = predict.canonical_pair_id_sql("sl", "ul", "sr", "ur")
    q = (
        f"SELECT {expr_ab} FROM (VALUES "
        "('src_crm', '10', 'NORM_ERP', '20'), "
        "('erp', '20', '  CRM ', '10'), "
        "('input_src_crm', '10', 'erp', '20'), "
        "('', '2', NULL, '10'), "
        "('default', '10', 'default', '2'), "
        "('crm', '10', 'erp', '99')"
        ") AS v(sl, ul, sr, ur)"
    )
    pids = [int(r[0]) for r in con.execute(q).fetchall()]
    assert pids[0] == pids[1] == pids[2]
    assert pids[3] == pids[4]
    assert pids[0] != pids[5]


def test_predict_and_tf_validation_and_relation_branches(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Cover sequence/relation inputs, pool join_key schemas, corrupt meta.json recovery, and validation guards in predict.py and tf.py."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE p_seq (unique_id INT, city VARCHAR); INSERT INTO p_seq VALUES (1, 'Manila'), (2, 'Manila');"
    )
    con.execute("CREATE TABLE p_seq2 (unique_id INT, city VARCHAR); INSERT INTO p_seq2 VALUES (3, 'Cebu');")
    lnk_seq = predict.create_splink_linker(
        con, ["p_seq"], {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("city")]}, validate_settings=False
    )
    assert isinstance(lnk_seq, Linker)

    con.execute("CREATE TABLE jk_pool (join_key_l INT, join_key_r INT); INSERT INTO jk_pool VALUES (1, 2);")
    jk_pq = predict.score_pool_pairs(lnk_seq, con.table("jk_pool"), tmp_path / "jk_out.parquet")
    assert jk_pq.is_file()

    # Corrupt meta.json recovery + sequence multi-table TF + relation lookup + register=False
    cdir = tmp_path / "tf_corrupt"
    cdir.mkdir()
    splink_tf.compute_tf_table(con, ["p_seq", "p_seq2"], "city", cache_dir=cdir)
    (cdir / "tf_city.meta.json").write_text("{corrupt", encoding="utf-8")
    assert splink_tf.compute_tf_table(con, ["p_seq", "p_seq2"], "city", cache_dir=cdir) == "tf_city"
    assert splink_tf.register_term_frequency_lookup(lnk_seq, con, con.table("tf_city"), "city") is not None
    assert splink_tf.materialize_tf_tables(
        con, lnk_seq, ["p_seq"], cache_dir=cdir, columns=["city", "city", "bad;col"], register=False
    ) == ["tf_city"]

    for bad_call in (
        lambda: splink_tf.tf_table_name("bad;col"),
        lambda: splink_tf.compute_tf_table(con, [], "city"),
        lambda: splink_tf.register_term_frequency_lookup(lnk_seq, con, tmp_path / "missing.parquet", "city"),
        lambda: predict.create_splink_linker(
            con, [], {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("city")]}
        ),
        lambda: predict.create_splink_linker(
            con,
            123,  # type: ignore[arg-type]
            {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("city")]},
        ),
        lambda: predict.create_splink_linker(
            con,
            {"a": 123},  # type: ignore[dict-item]
            {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("city")]},
        ),
        lambda: predict.compute_blocked_pairs_for_chunk(lnk_seq, None, None, tmp_path / "bad.txt"),
        lambda: predict.score_blocked_pairs_chunk(lnk_seq, tmp_path / "no_such.parquet", tmp_path / "out.parquet"),
        lambda: predict.score_pool_pairs(lnk_seq, tmp_path / "no_pool.parquet", tmp_path / "out.parquet"),
        lambda: predict.score_pool_pairs(lnk_seq, "no_such_tbl", tmp_path / "out.parquet"),
        lambda: predict.score_pool_pairs(lnk_seq, 123, tmp_path / "out.parquet"),
    ):
        with pytest.raises((ValueError, TypeError, FileNotFoundError)):
            bad_call()


def test_tf_multifile_parquet_view_list_value_fingerprint(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify tf.py _extract_parquet_paths unpacks DuckDB list_value(...) / array_value(...) multi-file Parquet views."""
    import sqlglot

    con = ephemeral_duckdb_con
    p_a = tmp_path / "cities_part_a.parquet"
    p_b = tmp_path / "cities_part_b.parquet"
    pq.write_table(pa.table({"unique_id": [1, 2], "city": ["Manila", "Manila"]}), p_a)
    pq.write_table(pa.table({"unique_id": [3], "city": ["Cebu"]}), p_b)
    con.execute(f"CREATE VIEW multi_cities AS SELECT * FROM read_parquet([{sql_str(p_a)}, {sql_str(p_b)}])")
    con.execute("CREATE VIEW filtered_cities AS SELECT upper(city) AS city FROM multi_cities WHERE unique_id > 0")

    view_sqls = splink_tf._load_view_sqls(con)
    assert "list_value" in view_sqls["multi_cities"].lower()
    fp = splink_tf._parquet_view_fingerprint("multi_cities", "city", view_sqls)
    assert fp is not None
    assert fp[:2] == (3, 3)
    assert splink_tf._parquet_view_fingerprint("filtered_cities", "city", view_sqls) is None

    arr_expr = (
        sqlglot.parse_one(f"SELECT * FROM read_parquet(array_value({sql_str(p_a)}, {sql_str(p_b)}))", read="duckdb")
        .args["from_"]
        .this
    )
    assert splink_tf._extract_parquet_paths(arr_expr) == [p_a.as_posix(), p_b.as_posix()]

    # In-memory reuse path (_get_inmem_sig) + disk cache mount/invalidation
    assert splink_tf.compute_tf_table(con, "filtered_cities", "city", cache_dir=None) == "tf_city"
    assert splink_tf.compute_tf_table(con, "filtered_cities", "city", cache_dir=None) == "tf_city"

    cdir = tmp_path / "multi_tf_cache"
    cdir.mkdir()
    splink_tf.compute_tf_table(con, "multi_cities", "city", cache_dir=cdir)
    assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["Manila"] == pytest.approx(2.0 / 3.0)

    con.execute("DROP VIEW tf_city")
    assert splink_tf.compute_tf_table(con, "multi_cities", "city", cache_dir=cdir) == "tf_city"
    assert table_exists(con, "tf_city")

    time.sleep(0.01)
    pq.write_table(pa.table({"unique_id": [3, 4], "city": ["Cebu", "Cebu"]}), p_b)
    splink_tf.compute_tf_table(con, "multi_cities", "city", cache_dir=cdir)
    assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["Cebu"] == pytest.approx(0.5)


def test_f098_compute_pool_flip_rate_canonicalizes_swapped_lr_without_pair_id(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify F-098: compute_pool_flip_rate fallback join matches swapped (l, r) pairs when pair_id is absent."""
    con = ephemeral_duckdb_con
    p_prev = tmp_path / "prev_single.parquet"
    p_curr = tmp_path / "curr_single.parquet"
    pq.write_table(
        pa.table({"unique_id_l": ["1", "2", "3"], "unique_id_r": ["10", "20", "30"], "match_weight": [2.0, -2.0, 2.0]}),
        p_prev,
    )
    # Pair (1,10) swapped to (10,1) stays >=0 (no flip); (2,20) swapped to (20,2) flips <0 -> >=0; (3,30) stays >=0
    pq.write_table(
        pa.table({"unique_id_l": ["10", "20", "3"], "unique_id_r": ["1", "2", "30"], "match_weight": [3.0, 2.0, 2.5]}),
        p_curr,
    )
    flips_s, rate_s = predict.compute_pool_flip_rate(con, p_prev, p_curr, threshold_weight=0.0)
    assert flips_s == 1
    assert rate_s == pytest.approx(1.0 / 3.0)

    ms_prev = tmp_path / "prev_ms.parquet"
    ms_curr = tmp_path / "curr_ms.parquet"
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["a", "a"],
                "unique_id_l": ["1", "2"],
                "source_dataset_r": ["b", "b"],
                "unique_id_r": ["1", "2"],
                "match_weight": [3.0, -3.0],
            }
        ),
        ms_prev,
    )
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["b", "b"],
                "unique_id_l": ["1", "2"],
                "source_dataset_r": ["a", "a"],
                "unique_id_r": ["1", "2"],
                "match_weight": [4.0, 4.0],
            }
        ),
        ms_curr,
    )
    flips_ms, rate_ms = predict.compute_pool_flip_rate(con, ms_prev, ms_curr, threshold_weight=0.0)
    assert flips_ms == 1
    assert rate_ms == pytest.approx(0.5)


def test_tf_generation_counters_and_parquet_view_fingerprints(tmp_path: Path) -> None:
    """Verify O(1) TF generation counters and Parquet view fingerprints."""
    from fused_engine.splink_layer import tf as splink_tf

    con = duckdb.connect(":memory:")
    try:
        assert splink_tf.track_table_mutation(42, "tbl") == 0  # type: ignore[arg-type]
        assert splink_tf._table_mutation_gen(42, "tbl") == (0, 0)  # type: ignore[arg-type]

        assert splink_tf._table_mutation_gen(con, "cities") == (0, 0)
        assert splink_tf.track_table_mutation(con, '"Cities"') == 1
        assert splink_tf.track_table_mutation(con, "cities") == 2
        assert splink_tf._table_mutation_gen(con, "cities") == (0, 2)
        splink_tf.invalidate_tf_cache(con)
        splink_tf.invalidate_tf_cache(con)
        assert splink_tf._table_mutation_gen(con, "cities") == (2, 2)
        splink_tf.invalidate_tf_cache(con, "cities")
        assert splink_tf._table_mutation_gen(con, "cities") == (2, 3)

        pq_path = tmp_path / "tf_gen.parquet"
        pq.write_table(pa.table({"unique_id": [1, 2], "city": ["A", "B"]}), pq_path)
        con.execute(f"CREATE VIEW v_pq AS SELECT * FROM read_parquet('{pq_path.as_posix()}')")
        view_sqls = splink_tf._load_view_sqls(con)
        fp_pq0 = splink_tf._table_col_fingerprint(con, "v_pq", "city", '"city"', view_sqls)
        assert fp_pq0[:2] == (2, 2)
        assert fp_pq0[2].endswith(":2:0")
        splink_tf.track_table_mutation(con, "v_pq")
        fp_pq1 = splink_tf._table_col_fingerprint(con, "v_pq", "city", '"city"', view_sqls)
        assert fp_pq1[:2] == fp_pq0[:2]
        assert fp_pq1[2].endswith(":2:1")
        assert fp_pq1[2] != fp_pq0[2]

        con_clean = duckdb.connect(":memory:")
        try:
            con_clean.execute(f"CREATE VIEW v_pq AS SELECT * FROM read_parquet('{pq_path.as_posix()}')")
            fp_clean = splink_tf._table_col_fingerprint(
                con_clean, "v_pq", "city", '"city"', splink_tf._load_view_sqls(con_clean)
            )
            assert not fp_clean[2].endswith(":0:0")
        finally:
            con_clean.close()
    finally:
        con.close()


def test_tf_base_table_nested_view_and_unregistered_fingerprints() -> None:
    """Verify base-table metadata, nested view fallback, and unregistered relation bypass."""
    from fused_engine.splink_layer import tf as splink_tf

    con = duckdb.connect(":memory:")
    try:
        con.register("ephem_rel", pa.table({"unique_id": [1, 2], "city": ["X", "Y"]}))
        fp_u1 = splink_tf._table_col_fingerprint(con, "ephem_rel", "city", '"city"', {})
        fp_u2 = splink_tf._table_col_fingerprint(con, "ephem_rel", "city", '"city"', {})
        assert fp_u1[:2] == (0, 0)
        assert fp_u1[2].startswith("unregistered:")
        assert fp_u1[2] != fp_u2[2]

        con.execute("CREATE TABLE base_t (id BIGINT, city VARCHAR); INSERT INTO base_t VALUES (1, 'A'), (2, 'B');")
        con.execute("CREATE TABLE empty_t (id BIGINT, city VARCHAR);")
        tmeta = splink_tf._load_table_meta(con)
        assert tmeta["base_t"][0] > 0
        assert tmeta["base_t"][1] == 2
        assert tmeta["empty_t"][1] == 0
        assert "CREATE TABLE" in tmeta["base_t"][2].upper()
        rg, dirty = splink_tf._storage_col_meta(con, "base_t", "city")
        assert dirty is False
        assert len(rg) >= 1
        assert rg[0][0] == 0
        assert rg[0][1] == 2
        assert isinstance(rg[0][2], str)
        assert "A" in rg[0][3]
        assert "B" in rg[0][3]
        assert rg[0][4] is False
        assert splink_tf._storage_col_meta(con, "missing_table_xyz", "city") == ([], False)

        fp_base_auto = splink_tf._table_col_fingerprint(con, "base_t", "city", '"city"', {})
        fp_base_pass = splink_tf._table_col_fingerprint(con, "base_t", "city", '"city"', {}, table_meta=tmeta)
        assert fp_base_auto == fp_base_pass

        con.execute("CREATE VIEW v_mid AS SELECT id, upper(city) AS city FROM base_t WHERE id > 0")
        con.execute("CREATE VIEW v_top AS SELECT id, city FROM v_mid")
        v_sqls = splink_tf._load_view_sqls(con)
        assert splink_tf._relation_describe_sig(con, "v_top") == [("id", "BIGINT"), ("city", "VARCHAR")]
        fp_top1 = splink_tf._table_col_fingerprint(con, "v_top", "city", '"city"', v_sqls)
        assert fp_top1[:2] == (0, 0)
        assert len(fp_top1[2]) == 64
        con.execute("UPDATE base_t SET city = 'Z' WHERE id = 1")
        fp_top2 = splink_tf._table_col_fingerprint(con, "v_top", "city", '"city"', v_sqls)
        assert fp_top2[2] != fp_top1[2]
    finally:
        con.close()


def test_pr43_62_82_114_115_117_tf_nan_and_cache_invalidation(tmp_path: Path) -> None:
    """Verify PR43-62 NaN exclusion, PR43-82 renamed view column update, PR43-114 WHERE Parquet view, PR43-115 cross-cache mount, PR43-117 DELETE invalidation."""
    con = duckdb.connect(":memory:")
    try:
        # PR43-62: NaN in DOUBLE column must not enter TF groups or denominator
        con.execute(
            "CREATE TABLE dbl_t (id INT, amt DOUBLE); INSERT INTO dbl_t VALUES (1, 10.0), (2, 20.0), (3, 'NaN'::DOUBLE);"
        )
        splink_tf.compute_tf_table(con, "dbl_t", "amt", cache_dir=None)
        amt_tf = dict(con.execute("SELECT amt, tf_amt FROM tf_amt").fetchall())
        assert len(amt_tf) == 2
        assert amt_tf[10.0] == pytest.approx(0.5)
        assert amt_tf[20.0] == pytest.approx(0.5)

        # PR43-82: renamed/derived view column invalidates on base table UPDATE
        con.execute(
            "CREATE TABLE raw_names (id INT, raw_sn VARCHAR); INSERT INTO raw_names VALUES (1, 'Smith'), (2, 'Jones'), (3, 'Brown'), (4, 'White');"
        )
        con.execute("CREATE VIEW v_renamed AS SELECT id, upper(raw_sn) AS surname FROM raw_names WHERE id > 0")
        c_ren = tmp_path / "c_ren"
        splink_tf.compute_tf_table(con, "v_renamed", "surname", cache_dir=c_ren)
        assert dict(con.execute("SELECT surname, tf_surname FROM tf_surname").fetchall())["SMITH"] == pytest.approx(
            0.25
        )
        con.execute("UPDATE raw_names SET raw_sn = 'Smith' WHERE id IN (2, 3, 4)")
        splink_tf.compute_tf_table(con, "v_renamed", "surname", cache_dir=c_ren)
        assert dict(con.execute("SELECT surname, tf_surname FROM tf_surname").fetchall())["SMITH"] == pytest.approx(1.0)

        # PR43-114: WHERE/expression view directly over read_parquet(...) invalidates on in-place Parquet overwrite
        pq_where = tmp_path / "where_src.parquet"
        pq.write_table(pa.table({"id": [1, 2, 3, 4], "city": ["Manila", "Cebu", "Davao", "Iloilo"]}), pq_where)
        con.execute(
            f"CREATE VIEW v_pq_where AS SELECT id, upper(city) AS city FROM read_parquet({sql_str(pq_where)}) WHERE id > 0"
        )
        c_wh = tmp_path / "c_where"
        splink_tf.compute_tf_table(con, "v_pq_where", "city", cache_dir=c_wh)
        assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["MANILA"] == pytest.approx(0.25)
        time.sleep(0.02)
        pq.write_table(pa.table({"id": [1, 2, 3, 4], "city": ["Manila", "Manila", "Manila", "Manila"]}), pq_where)
        splink_tf.compute_tf_table(con, "v_pq_where", "city", cache_dir=c_wh)
        assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["MANILA"] == pytest.approx(1.0)

        # PR43-115: shared DuckDB connection switching between two cache_dirs must remount tf_view to matching cache_dir
        con.execute("CREATE TABLE ds_a (city VARCHAR); INSERT INTO ds_a VALUES ('A'), ('A'), ('B');")
        con.execute("CREATE TABLE ds_b (city VARCHAR); INSERT INTO ds_b VALUES ('A'), ('B'), ('B');")
        c_a, c_b = tmp_path / "c_a", tmp_path / "c_b"
        splink_tf.compute_tf_table(con, "ds_a", "city", cache_dir=c_a)
        assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["A"] == pytest.approx(2.0 / 3.0)
        splink_tf.compute_tf_table(con, "ds_b", "city", cache_dir=c_b)
        assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["A"] == pytest.approx(1.0 / 3.0)
        splink_tf.compute_tf_table(con, "ds_a", "city", cache_dir=c_a)
        assert dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())["A"] == pytest.approx(2.0 / 3.0)

        # PR43-117: DELETE FROM on base table must invalidate TF cache
        con.execute(
            "CREATE TABLE del_t (id INT, tag VARCHAR); INSERT INTO del_t VALUES (1, 'Rare'), (2, 'Common'), (3, 'Common'), (4, 'Common');"
        )
        c_del = tmp_path / "c_del"
        splink_tf.compute_tf_table(con, "del_t", "tag", cache_dir=c_del)
        assert dict(con.execute("SELECT tag, tf_tag FROM tf_tag").fetchall())["Rare"] == pytest.approx(0.25)
        con.execute("DELETE FROM del_t WHERE tag = 'Common'")
        splink_tf.compute_tf_table(con, "del_t", "tag", cache_dir=c_del)
        assert dict(con.execute("SELECT tag, tf_tag FROM tf_tag").fetchall())["Rare"] == pytest.approx(1.0)
    finally:
        con.close()


def test_predict_prior_threshold_and_empty_pool_flip_rate(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify prior-only +inf/-inf/NaN/bool threshold guards and empty-pool compute_pool_flip_rate handling."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE pr_src (unique_id INT, fn VARCHAR); INSERT INTO pr_src VALUES (1, 'Ada'), (2, 'Ada');")
    con.execute("CREATE TABLE pr_pool (unique_id_l INT, unique_id_r INT); INSERT INTO pr_pool VALUES (1, 2);")
    lnk = predict.create_splink_linker(
        con,
        "pr_src",
        {"link_type": "dedupe_only", "probability_two_random_records_match": 0.5, "comparisons": []},
        tmp_path / "pr_lnk",
        validate_settings=False,
    )
    empty_prev = tmp_path / "empty_prev.parquet"
    empty_curr = tmp_path / "empty_curr.parquet"
    pq.write_table(
        pa.table({"pair_id": pa.array([], type=pa.uint64()), "match_weight": pa.array([], type=pa.float64())}),
        empty_prev,
    )
    pq.write_table(
        pa.table({"pair_id": pa.array([], type=pa.uint64()), "match_weight": pa.array([], type=pa.float64())}),
        empty_curr,
    )

    # Act
    out_pos_inf = predict.score_pool_pairs(
        lnk, "pr_pool", tmp_path / "pool_pinf.parquet", threshold_match_weight=float("inf")
    )
    out_neg_inf = predict.score_pool_pairs(
        lnk, "pr_pool", tmp_path / "pool_ninf.parquet", threshold_match_weight=float("-inf")
    )
    flips_empty, rate_empty = predict.compute_pool_flip_rate(con, empty_prev, empty_curr, threshold_weight=0.0)

    # Assert
    assert con.read_parquet(str(out_pos_inf)).fetchall() == []
    assert len(con.read_parquet(str(out_neg_inf)).fetchall()) == 1
    assert (flips_empty, rate_empty) == (0, 0.0)
    with pytest.raises(ValueError, match="real number"):
        predict.score_pool_pairs(lnk, "pr_pool", tmp_path / "pool_bool.parquet", threshold_match_weight=True)
    with pytest.raises(ValueError, match="NaN"):
        predict.score_pool_pairs(lnk, "pr_pool", tmp_path / "pool_nan.parquet", threshold_match_weight=float("nan"))


def test_tf_fingerprint_internals_storage_and_parquet_guards(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify _storage_table_has_updates, _base_table_content_sig, _parquet_ref_sigs, and _view_points_to_parquet."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tf_clean (id INT, city VARCHAR); INSERT INTO tf_clean VALUES (1, 'A'), (2, 'B');")
    con.execute("CREATE TABLE tf_upd (id INT, raw_sn VARCHAR); INSERT INTO tf_upd VALUES (1, 'Smith'), (2, 'Jones');")
    con.execute("UPDATE tf_upd SET raw_sn = 'Brown' WHERE id = 1")
    con.execute("CREATE TABLE tf_alt (id INT, city VARCHAR); INSERT INTO tf_alt VALUES (1, 'A'), (2, 'C');")

    missing_pq = tmp_path / "missing.parquet"
    corrupt_pq = tmp_path / "corrupt.parquet"
    corrupt_pq.write_text("not a parquet", encoding="utf-8")
    valid_pq = tmp_path / "valid.parquet"
    other_pq = tmp_path / "other.parquet"
    pq.write_table(pa.table({"id": [1, 2], "city": ["A", "B"]}), valid_pq)
    pq.write_table(pa.table({"id": [1], "city": ["C"]}), other_pq)
    con.execute(f"CREATE VIEW v_two_pq AS SELECT * FROM read_parquet([{sql_str(valid_pq)}, {sql_str(other_pq)}])")
    con.execute(f"CREATE VIEW v_other_pq AS SELECT * FROM read_parquet({sql_str(other_pq)})")

    # Act / Assert: storage update & content sig & fingerprint
    assert splink_tf._storage_table_has_updates(con, "tf_clean") is False
    assert splink_tf._storage_table_has_updates(con, "tf_upd") is True
    assert splink_tf._storage_table_has_updates(con, "missing_tbl_xyz") is False
    sig_clean = splink_tf._base_table_content_sig(con, "tf_clean")
    assert sig_clean is not None
    assert sig_clean[0] == 2
    assert sig_clean[1] != "2"
    assert splink_tf._base_table_content_sig(con, "missing_tbl_xyz") is None

    fp_upd = splink_tf._base_table_col_fingerprint(con, "tf_upd", "id", (1, 2, "CREATE TABLE tf_upd"), (0, 0))
    assert fp_upd[2].startswith("dirty:")
    fp_cnt = splink_tf._base_table_col_fingerprint(con, "tf_clean", "city", (1, 999, "CREATE TABLE tf_clean"), (0, 0))
    assert fp_cnt[:2] == (2, 2)
    with patch.object(splink_tf, "_storage_col_meta", return_value=([], False)):
        fp_c1 = splink_tf._base_table_col_fingerprint(con, "tf_clean", "city", (1, 2, "CREATE TABLE"), (0, 0))
        fp_c2 = splink_tf._base_table_col_fingerprint(con, "tf_alt", "city", (1, 2, "CREATE TABLE"), (0, 0))
        assert fp_c1[2] != fp_c2[2]

    # Parquet refs & _view_points_to_parquet
    refs = splink_tf._parquet_ref_sigs([str(missing_pq), str(corrupt_pq), str(valid_pq)], "city")
    assert len(refs) == 3
    assert refs[0][0] == "missing"
    assert refs[1][0] == "unreadable"
    assert refs[2][3] == 2
    assert splink_tf._view_points_to_parquet(con, "tf_clean", valid_pq) is False
    assert splink_tf._view_points_to_parquet(con, "no_such_view", valid_pq) is False
    assert splink_tf._view_points_to_parquet(con, "v_two_pq", valid_pq) is False
    assert splink_tf._view_points_to_parquet(con, "v_other_pq", valid_pq) is False
    assert splink_tf._view_points_to_parquet(con, "v_other_pq", other_pq) is True


def test_tf_float_guards_and_reuse_existing_tf(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    """Verify _has_float_col, non-float sibling TF computation, and _can_reuse_existing_tf."""
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tf_clean (id INT, city VARCHAR); INSERT INTO tf_clean VALUES (1, 'A'), (2, 'B');")
    con.execute(
        "CREATE TABLE tf_flt_mix (a_dbl DOUBLE, z_dbl DOUBLE, city VARCHAR); INSERT INTO tf_flt_mix VALUES (1.0, 2.0, 'Manila');"
    )
    con.execute("CREATE TABLE tf_flt_only (city REAL); INSERT INTO tf_flt_only VALUES (1.5);")

    # _has_float_col and non-float VARCHAR with float sibling columns
    assert splink_tf._has_float_col(con, ["tf_flt_mix"], "city") is False
    assert splink_tf._has_float_col(con, ["tf_flt_mix", "tf_flt_only"], "city") is True
    assert splink_tf.compute_tf_table(con, "tf_flt_mix", "city", cache_dir=None) == "tf_city"

    # _can_reuse_existing_tf prefers existing aligned view without remounting, and remounts when dropped
    cdir = tmp_path / "reuse_cache"
    splink_tf.compute_tf_table(con, "tf_clean", "city", cache_dir=cdir)
    sig_tf = splink_tf._compute_tf_signature(con, ["tf_clean"], "city")
    with patch.object(splink_tf, "_mount_cached_tf_parquet", side_effect=AssertionError("unexpected remount")):
        assert splink_tf._can_reuse_existing_tf(con, "tf_city", '"tf_city"', cdir, sig_tf) is True
    con.execute("DROP VIEW tf_city")
    assert splink_tf._can_reuse_existing_tf(con, "tf_city", '"tf_city"', cdir, sig_tf) is True
    assert table_exists(con, "tf_city")


def test_predict_linker_inputs_norm_fallback_and_chunk_validation(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify sequence relation inputs, norm_->src_ fallback, nested temp_dir, default validation, and chunk bounds."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE src_alpha (unique_id INT, fn VARCHAR); INSERT INTO src_alpha VALUES (1, 'Ada'); "
        "CREATE TABLE src_beta (unique_id INT, fn VARCHAR); INSERT INTO src_beta VALUES (2, 'Ada');"
    )
    rel_a = con.table("src_alpha")
    nested_dir = tmp_path / "nested" / "deep_lnk"
    sc_link = {"link_type": "link_only", "comparisons": [cl.ExactMatch("fn")]}

    lnk_seq = predict.create_splink_linker(con, cast("Any", ["src_beta", rel_a]), sc_link, temp_dir=nested_dir)
    assert nested_dir.is_dir()
    assert set(lnk_seq._input_tables_dict) == {"src_beta", rel_a.alias}
    assert "__input_0" not in lnk_seq._input_tables_dict

    lnk_norm = predict.create_splink_linker(
        con, {"alpha": "norm_alpha"}, {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}
    )
    assert isinstance(lnk_norm, Linker)

    with pytest.raises(ValueError, match="single input table"):
        predict.create_splink_linker(
            con, {"a": "src_alpha", "b": "src_beta"}, {"link_type": "dedupe_only", "comparisons": []}
        )

    for lc, rc in [((0, 1), None), ((2, 1), None), (None, (0, 1)), (None, (2, 1)), (None, (1, 0))]:
        with pytest.raises(ValueError, match="bounds"):
            predict.compute_blocked_pairs_for_chunk(lnk_norm, lc, rc, tmp_path / "bad_chunk.parquet")

    dummy_pq = tmp_path / "dummy_blk.parquet"
    pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2]}), dummy_pq)
    dead_lnk = cast("Linker", SimpleNamespace(_db_api=SimpleNamespace()))
    with pytest.raises(ValueError, match="active DuckDB connection"):
        predict.compute_blocked_pairs_for_chunk(dead_lnk, (1, 1), (1, 1), tmp_path / "dead1.parquet")
    with pytest.raises(ValueError, match="active DuckDB connection"):
        predict.score_blocked_pairs_chunk(dead_lnk, dummy_pq, tmp_path / "dead2.parquet")
    with pytest.raises(ValueError, match="active DuckDB connection"):
        predict.score_pool_pairs(dead_lnk, dummy_pq, tmp_path / "dead3.parquet")


def test_predict_prior_only_chunk_and_threshold_defaults(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify prior-only score_blocked_pairs_chunk, default -8.0 threshold, multi-source join_key splitting, and wide retain flags."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE pr1 (unique_id INT, fn VARCHAR); INSERT INTO pr1 VALUES (1, 'Ada'), (2, 'Ada'); "
        "CREATE TABLE pr2 (unique_id INT, fn VARCHAR); INSERT INTO pr2 VALUES (3, 'Ada'); "
        "CREATE TABLE pr3 (unique_id INT, fn VARCHAR); INSERT INTO pr3 VALUES (4, 'Ada');"
    )
    p_hi = 1.0 / (1.0 + 2.0**7.5)  # mw = -7.5
    p_lo = 1.0 / (1.0 + 2.0**8.5)  # mw = -8.5
    lnk_hi = predict.create_splink_linker(
        con,
        "pr1",
        {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": p_hi,
            "comparisons": [],
            "blocking_rules_to_generate_predictions": [block_on("fn")],
        },
        validate_settings=False,
    )
    lnk_lo = predict.create_splink_linker(
        con,
        "pr1",
        {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": p_lo,
            "comparisons": [],
            "blocking_rules_to_generate_predictions": [block_on("fn")],
        },
        validate_settings=False,
    )
    blk1 = predict.compute_blocked_pairs_for_chunk(lnk_hi, (1, 1), (1, 1), tmp_path / "blk1.parquet")

    assert (
        len(
            con.read_parquet(str(predict.score_blocked_pairs_chunk(lnk_hi, blk1, tmp_path / "s_hi.parquet"))).fetchall()
        )
        == 1
    )
    assert (
        len(
            con.read_parquet(str(predict.score_blocked_pairs_chunk(lnk_lo, blk1, tmp_path / "s_lo.parquet"))).fetchall()
        )
        == 0
    )
    assert (
        len(
            con.read_parquet(
                str(
                    predict.score_blocked_pairs_chunk(
                        lnk_lo, blk1, tmp_path / "s_none.parquet", threshold_match_weight=None
                    )
                )
            ).fetchall()
        )
        == 1
    )
    assert (
        len(
            con.read_parquet(
                str(
                    predict.score_blocked_pairs_chunk(
                        lnk_hi, blk1, tmp_path / "s_pinf.parquet", threshold_match_weight=float("inf")
                    )
                )
            ).fetchall()
        )
        == 0
    )
    assert (
        len(
            con.read_parquet(
                str(
                    predict.score_blocked_pairs_chunk(
                        lnk_lo, blk1, tmp_path / "s_ninf.parquet", threshold_match_weight=float("-inf")
                    )
                )
            ).fetchall()
        )
        == 1
    )

    lnk_ms2 = predict.create_splink_linker(
        con,
        {"s1": "pr1", "s2": "pr2"},
        {
            "link_type": "link_only",
            "probability_two_random_records_match": 0.5,
            "comparisons": [],
            "blocking_rules_to_generate_predictions": [block_on("fn")],
        },
        validate_settings=False,
    )
    blk2 = predict.compute_blocked_pairs_for_chunk(lnk_ms2, (1, 1), (1, 1), tmp_path / "blk2.parquet")
    sc2 = predict.score_blocked_pairs_chunk(lnk_ms2, blk2, tmp_path / "sc2.parquet")
    rows2 = con.read_parquet(str(sc2)).fetchall()
    cols2 = set(con.read_parquet(str(sc2)).columns)
    assert len(rows2) == 2
    assert {"source_dataset_l", "unique_id_l", "source_dataset_r", "unique_id_r", "match_key"} <= cols2

    explicit_blk = tmp_path / "explicit_blk.parquet"
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["s1"],
                "unique_id_l": [1],
                "source_dataset_r": ["s2"],
                "unique_id_r": [3],
                "match_key": ["2"],
            }
        ),
        explicit_blk,
    )
    sc_exp = con.read_parquet(
        str(predict.score_blocked_pairs_chunk(lnk_ms2, explicit_blk, tmp_path / "sc_exp.parquet"))
    ).fetchall()
    assert sc_exp[0][-1] == "2"

    no_mk_blk = tmp_path / "no_mk_blk.parquet"
    pq.write_table(pa.table({"join_key_l": ["s1-__-1"], "join_key_r": ["s2-__-3"]}), no_mk_blk)
    sc_nomk = con.read_parquet(
        str(predict.score_blocked_pairs_chunk(lnk_ms2, no_mk_blk, tmp_path / "sc_nomk.parquet"))
    ).fetchall()
    assert sc_nomk[0][-1] == "0"

    lnk_cmp = predict.create_splink_linker(
        con, "pr1", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    sc_wide = predict.score_blocked_pairs_chunk(
        lnk_cmp,
        blk1,
        tmp_path / "sc_wide.parquet",
        threshold_match_weight=-20.0,
        retain_matching_columns=True,
        retain_intermediate_calculation_columns=True,
    )
    assert {"fn_l", "fn_r", "mw_fn"} <= set(con.read_parquet(str(sc_wide)).columns)


def test_predict_pool_pairs_variants_and_missing_schema(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify SplinkDataFrame/Path/str pool inputs, single-source default src_dataset fallback, multisource pool scoring, and schema errors."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE pp_a (unique_id INT, fn VARCHAR); INSERT INTO pp_a VALUES (1, 'Ada'), (2, 'Ada'); "
        "CREATE TABLE pp_b (unique_id INT, fn VARCHAR); INSERT INTO pp_b VALUES (10, 'Ada');"
    )
    lnk_1s = predict.create_splink_linker(
        con, "pp_a", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
    )
    lnk_1s_prior = predict.create_splink_linker(
        con,
        "pp_a",
        {"link_type": "dedupe_only", "probability_two_random_records_match": 0.5, "comparisons": []},
        validate_settings=False,
    )
    lnk_2s = predict.create_splink_linker(
        con,
        {"sa": "pp_a", "sb": "pp_b"},
        {"link_type": "link_only", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )

    con.execute("CREATE TABLE pp_sdf_src (unique_id_l INT, unique_id_r INT); INSERT INTO pp_sdf_src VALUES (1, 2);")
    pool_sdf = DuckDBAPI(con).register(con.table("pp_sdf_src"), table_name="__splink__pool_in")
    out_sdf = predict.score_pool_pairs(lnk_1s, pool_sdf, tmp_path / "pool_sdf.parquet")
    assert len(con.read_parquet(str(out_sdf)).fetchall()) == 1

    pool_pq = tmp_path / "pool_in.parquet"
    pq.write_table(
        pa.table(
            {"unique_id_l": [1], "unique_id_r": [2], "source_dataset_l": ["crm_x"], "source_dataset_r": ["crm_x"]}
        ),
        pool_pq,
    )
    out_path = predict.score_pool_pairs(lnk_1s, pool_pq, tmp_path / "pool_path.parquet")
    out_str = predict.score_pool_pairs(
        lnk_1s_prior, str(pool_pq), tmp_path / "pool_str_prior.parquet", threshold_match_weight=None
    )
    assert con.read_parquet(str(out_path)).select("source_dataset_l").fetchone() == ("crm_x",)
    assert con.read_parquet(str(out_str)).select("source_dataset_l").fetchone() == ("crm_x",)

    con.execute(
        "CREATE TABLE pp_null_src (unique_id_l INT, unique_id_r INT, source_dataset_l VARCHAR); INSERT INTO pp_null_src VALUES (1, 2, NULL);"
    )
    con.execute(
        "CREATE TABLE pp_blank_src (unique_id_l INT, unique_id_r INT, source_dataset_l VARCHAR); INSERT INTO pp_blank_src VALUES (1, 2, '   ');"
    )
    out_null = predict.score_pool_pairs(lnk_1s, "pp_null_src", tmp_path / "pool_null_src.parquet")
    out_blank = predict.score_pool_pairs(lnk_1s, "pp_blank_src", tmp_path / "pool_blank_src.parquet")
    assert con.read_parquet(str(out_null)).select("source_dataset_l").fetchone() == ("default",)
    assert con.read_parquet(str(out_blank)).select("source_dataset_l").fetchone() == ("default",)

    con.execute(
        "CREATE TABLE pp_ms (source_dataset_l VARCHAR, unique_id_l INT, source_dataset_r VARCHAR, unique_id_r INT); "
        "INSERT INTO pp_ms VALUES ('sa', 1, 'sb', 10);"
    )
    out_ms = predict.score_pool_pairs(lnk_2s, "pp_ms", tmp_path / "pool_ms.parquet")
    ms_cols = set(con.read_parquet(str(out_ms)).columns)
    assert "mw_fn" not in ms_cols
    assert con.read_parquet(str(out_ms)).select("source_dataset_l, source_dataset_r").fetchone() == ("sa", "sb")

    with pytest.raises(FileNotFoundError, match="Pool pairs file does not exist"):
        predict.score_pool_pairs(lnk_1s, str(tmp_path / "missing_pool_str.parquet"), tmp_path / "missing_out.parquet")

    con.execute("CREATE TABLE pp_bad (foo INT); INSERT INTO pp_bad VALUES (1);")
    with pytest.raises(ValueError, match="pool_pairs_table schema"):
        predict.score_pool_pairs(lnk_1s, "pp_bad", tmp_path / "bad_schema.parquet")


def test_predict_flip_rate_id_resolution_and_missing_files(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify compute_pool_flip_rate missing files, default threshold=0.0, asymmetric pair_id, source canon, and ID resolution tiers."""
    con = ephemeral_duckdb_con
    missing_pq = tmp_path / "nope.parquet"

    p_def_prev = tmp_path / "def_prev.parquet"
    p_def_curr = tmp_path / "def_curr.parquet"
    pq.write_table(pa.table({"pair_id": pa.array([1, 2], type=pa.uint64()), "match_weight": [-0.5, 1.5]}), p_def_prev)
    pq.write_table(pa.table({"pair_id": pa.array([1, 2], type=pa.uint64()), "match_weight": [0.5, 1.5]}), p_def_curr)
    assert predict.compute_pool_flip_rate(con, missing_pq, p_def_curr) == (0, 0.0)
    assert predict.compute_pool_flip_rate(con, p_def_prev, missing_pq) == (0, 0.0)
    assert predict.compute_pool_flip_rate(con, missing_pq, missing_pq) == (0, 0.0)
    flips_def, rate_def = predict.compute_pool_flip_rate(con, p_def_prev, p_def_curr)
    assert flips_def == 1
    assert rate_def == pytest.approx(0.5)

    # Asymmetric pair_id + asymmetric source_dataset_l/r
    asym_prev = tmp_path / "asym_prev.parquet"
    asym_curr = tmp_path / "asym_curr.parquet"
    pq.write_table(
        pa.table(
            {
                "pair_id": pa.array([1], type=pa.uint64()),
                "source_dataset_l": ["a"],
                "unique_id_l": ["1"],
                "source_dataset_r": ["b"],
                "unique_id_r": ["2"],
                "match_weight": [1.0],
            }
        ),
        asym_prev,
    )
    pq.write_table(pa.table({"unique_id_l": ["2"], "unique_id_r": ["1"], "match_weight": [-1.0]}), asym_curr)
    flips_asym, rate_asym = predict.compute_pool_flip_rate(con, asym_prev, asym_curr)
    assert flips_asym == 1
    assert rate_asym == pytest.approx(1.0)

    # Multi-source canon distinguishes ('a','1','b','2') from ('b','1','a','2') even when UIDs {1,2} match
    ms_prev = tmp_path / "ms_distinct_prev.parquet"
    ms_curr = tmp_path / "ms_distinct_curr.parquet"
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["a"],
                "unique_id_l": ["1"],
                "source_dataset_r": ["b"],
                "unique_id_r": ["2"],
                "match_weight": [2.0],
            }
        ),
        ms_prev,
    )
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["b"],
                "unique_id_l": ["1"],
                "source_dataset_r": ["a"],
                "unique_id_r": ["2"],
                "match_weight": [2.0],
            }
        ),
        ms_curr,
    )
    flips_ms, rate_ms = predict.compute_pool_flip_rate(con, ms_prev, ms_curr, threshold_weight=0.0)
    assert flips_ms == 2
    assert rate_ms == pytest.approx(1.0)

    # Loop 2 (*_id) preferred over plain paired columns (name_l/r) and skips source_dataset_* & unpaired_id_l
    t2_prev = tmp_path / "t2_prev.parquet"
    t2_curr = tmp_path / "t2_curr.parquet"
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["a", "a"],
                "source_dataset_r": ["b", "b"],
                "name_l": ["same", "same"],
                "name_r": ["same", "same"],
                "unpaired_id_l": ["u1", "u2"],
                "cust_id_l": ["c1", "c2"],
                "cust_id_r": ["d1", "d2"],
                "match_weight": [2.0, -2.0],
            }
        ),
        t2_prev,
    )
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["a", "a"],
                "source_dataset_r": ["b", "b"],
                "name_l": ["same", "same"],
                "name_r": ["same", "same"],
                "cust_id_l": ["c1", "c2"],
                "cust_id_r": ["d1", "d2"],
                "match_weight": [2.0, 2.0],
            }
        ),
        t2_curr,
    )
    flips_t2, rate_t2 = predict.compute_pool_flip_rate(con, t2_prev, t2_curr)
    assert flips_t2 == 1
    assert rate_t2 == pytest.approx(0.5)

    # Loop 3 (rec_l/rec_r) skips source_dataset_*, tf_*, gamma_*, bf_*, mw_*, and unpaired cols
    t3_prev = tmp_path / "t3_prev.parquet"
    t3_curr = tmp_path / "t3_curr.parquet"
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["a", "a"],
                "source_dataset_r": ["b", "b"],
                "tf_city_l": [0.5, 0.5],
                "tf_city_r": [0.5, 0.5],
                "gamma_fn_l": [1, 1],
                "gamma_fn_r": [1, 1],
                "bf_fn_l": [2.0, 2.0],
                "bf_fn_r": [2.0, 2.0],
                "mw_fn_l": [1.0, 1.0],
                "mw_fn_r": [1.0, 1.0],
                "unpaired_l": ["x", "y"],
                "rec_l": ["r1", "r2"],
                "rec_r": ["s1", "s2"],
                "match_weight": [2.0, -2.0],
            }
        ),
        t3_prev,
    )
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["a", "a"],
                "source_dataset_r": ["b", "b"],
                "tf_city_l": [0.5, 0.5],
                "tf_city_r": [0.5, 0.5],
                "rec_l": ["r1", "r2"],
                "rec_r": ["s1", "s2"],
                "match_weight": [2.0, 2.0],
            }
        ),
        t3_curr,
    )
    flips_t3, rate_t3 = predict.compute_pool_flip_rate(con, t3_prev, t3_curr)
    assert flips_t3 == 1
    assert rate_t3 == pytest.approx(0.5)

    # Fallback to join_key_{side} when no paired id column exists
    no_id_pq = tmp_path / "no_id.parquet"
    pq.write_table(pa.table({"only_l": [1], "match_weight": [1.0]}), no_id_pq)
    with pytest.raises(duckdb.BinderException, match="join_key_l"):
        predict.compute_pool_flip_rate(con, no_id_pq, no_id_pq)


def test_tf_edge_branches_and_invalid_caches(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    """Cover remaining tf.py branches: non-empty inmem invalidation, missing/incomplete meta, deep views, non-col exprs, and mount guards."""
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tf_edge (id INT, city VARCHAR); INSERT INTO tf_edge VALUES (1, 'Manila'), (2, 'Cebu');")
    splink_tf.compute_tf_table(con, "tf_edge", "city", cache_dir=None)
    assert splink_tf._get_inmem_sig(con, "tf_city") is not None
    splink_tf.invalidate_tf_cache(con)
    assert splink_tf._get_inmem_sig(con, "tf_city") is None
    assert splink_tf._get_inmem_sig(42, "tf_city") is None  # type: ignore[arg-type]

    cdir = tmp_path / "tf_edge_cache"
    cdir.mkdir()
    splink_tf.compute_tf_table(con, "tf_edge", "city", cache_dir=cdir)
    meta_p = cdir / "tf_city.meta.json"
    meta_p.unlink()
    assert splink_tf.compute_tf_table(con, "tf_edge", "city", cache_dir=cdir) == "tf_city"
    assert meta_p.is_file()
    meta_p.write_text(json.dumps({"column": "city"}), encoding="utf-8")
    assert splink_tf.compute_tf_table(con, "tf_edge", "city", cache_dir=cdir) == "tf_city"

    pq_src = tmp_path / "tf_view_src.parquet"
    pq.write_table(pa.table({"id": [1, 2], "city": ["Manila", "Cebu"]}), pq_src)
    con.execute(f"CREATE VIEW v_expr AS SELECT lower(city) AS city FROM read_parquet({sql_str(pq_src)})")
    con.execute(f"CREATE VIEW v_subq AS SELECT city FROM (SELECT city FROM read_parquet({sql_str(pq_src)}))")
    con.execute(f"CREATE VIEW v_star AS SELECT * FROM read_parquet({sql_str(pq_src)})")
    con.execute("CREATE VIEW v_c1 AS SELECT city FROM v_star")
    con.execute("CREATE VIEW v_c2 AS SELECT city FROM v_c1")
    con.execute("CREATE VIEW v_c3 AS SELECT city FROM v_c2")
    con.execute("CREATE VIEW v_c4 AS SELECT city FROM v_c3")
    con.execute("CREATE VIEW v_c5 AS SELECT city FROM v_c4")
    vsqls = splink_tf._load_view_sqls(con)
    assert splink_tf._parquet_view_fingerprint("v_expr", "city", vsqls) is None
    assert splink_tf._parquet_view_fingerprint("v_subq", "city", vsqls) is None
    assert splink_tf._parquet_view_fingerprint("v_c5", "city", vsqls) is None
    assert splink_tf._parquet_view_fingerprint("v_star", "missing_col", vsqls) is not None

    bad_pq = tmp_path / "bad_tf.parquet"
    bad_pq.write_text("corrupt", encoding="utf-8")
    fake_views = {
        "v_miss": f"CREATE VIEW v_miss AS SELECT city FROM read_parquet({sql_str(tmp_path / 'nope.parquet')})",
        "v_bad": f"CREATE VIEW v_bad AS SELECT city FROM read_parquet({sql_str(bad_pq)})",
    }
    assert splink_tf._parquet_view_fingerprint("v_miss", "city", fake_views) is None
    assert splink_tf._parquet_view_fingerprint("v_bad", "city", fake_views) is None
    assert splink_tf._extract_view_ref_tables("SELECT ((((") == []
    assert splink_tf._extract_view_parquet_paths("SELECT ((((") == []
    assert splink_tf._relation_describe_sig(con, "no_such_table_xyz") == []
    assert splink_tf._mount_cached_tf_parquet(con, "tf_city", '"tf_city"', None) is False
    assert splink_tf._mount_cached_tf_parquet(con, "tf_missing", '"tf_missing"', cdir) is False


def test_predict_default_validation_prior_only_single_and_temp_cleanup(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify create_splink_linker defaults validate_settings=True, prior-only single-table output omits source_dataset, and scoring drops __splink__in_%."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE p_val (unique_id INT, fn VARCHAR); INSERT INTO p_val VALUES (1, 'Alice'), (2, 'Alice'), (3, 'Bob');"
    )
    with pytest.raises(ValueError, match="single input table"):
        predict.create_splink_linker(con, {"a": "p_val", "b": "p_val"}, {"link_type": "dedupe_only", "comparisons": []})

    prior_lnk = predict.create_splink_linker(
        con, {"p_val": "p_val"}, {"link_type": "dedupe_only", "comparisons": []}, validate_settings=False
    )
    blk_pq = tmp_path / "prior_blk.parquet"
    pq.write_table(pa.table({"join_key_l": [1], "join_key_r": [2]}), blk_pq)
    scored_prior = predict.score_blocked_pairs_chunk(
        prior_lnk, blk_pq, tmp_path / "prior_scored.parquet", threshold_match_weight=None
    )
    prior_cols = set(con.read_parquet(str(scored_prior)).columns)
    assert {"unique_id_l", "unique_id_r", "match_weight", "match_probability"} <= prior_cols
    assert "source_dataset_l" not in prior_cols

    cmp_lnk = predict.create_splink_linker(
        con,
        {"p_val": "p_val"},
        SettingsCreator(
            link_type="dedupe_only",
            comparisons=[cl.ExactMatch("fn")],
            blocking_rules_to_generate_predictions=[block_on("fn")],
        ),
    )
    c1 = predict.compute_blocked_pairs_for_chunk(cmp_lnk, (1, 1), (1, 1), tmp_path / "clean_blk.parquet")
    predict.score_blocked_pairs_chunk(cmp_lnk, c1, tmp_path / "clean_scored.parquet", threshold_match_weight=-20.0)
    predict.score_pool_pairs(cmp_lnk, c1, tmp_path / "clean_pool.parquet", threshold_match_weight=None)
    leaked_in = [
        r[0]
        for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()
        if str(r[0]).startswith("__splink__in_")
    ]
    assert leaked_in == []


def test_compute_pool_flip_rate_fallback_id_and_asymmetric_src(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify compute_pool_flip_rate priority ID loop, paired suffix > 'source_dataset', and asymmetric source_dataset fallback."""
    con = ephemeral_duckdb_con
    # 1. Priority loop: unique_id_l/r beats preceding org_id_l/r
    p1_a, p1_b = tmp_path / "prio_a.parquet", tmp_path / "prio_b.parquet"
    pq.write_table(
        pa.table(
            {
                "org_id_l": [1, 1],
                "org_id_r": [2, 2],
                "unique_id_l": [10, 20],
                "unique_id_r": [11, 21],
                "match_weight": [2.0, -2.0],
            }
        ),
        p1_a,
    )
    pq.write_table(
        pa.table(
            {
                "org_id_l": [9, 9],
                "org_id_r": [8, 8],
                "unique_id_l": [10, 20],
                "unique_id_r": [11, 21],
                "match_weight": [2.0, 2.0],
            }
        ),
        p1_b,
    )
    assert predict.compute_pool_flip_rate(con, p1_a, p1_b, threshold_weight=0.0) == (1, 0.5)

    # 2. Unpaired extra_id_r + paired user_id_l/r ('user_id' > 'source_dataset') + non-id zkey_l/r ('zkey' > 'source_dataset')
    p2_a, p2_b = tmp_path / "uid_gt_a.parquet", tmp_path / "uid_gt_b.parquet"
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["s1", "s1"],
                "source_dataset_r": ["s2", "s2"],
                "extra_id_r": [99, 99],
                "user_id_l": ["u1", "u2"],
                "user_id_r": ["v1", "v2"],
                "match_weight": [1.0, -1.0],
            }
        ),
        p2_a,
    )
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["s1", "s1"],
                "source_dataset_r": ["s2", "s2"],
                "extra_id_r": [88, 88],
                "user_id_l": ["u1", "u2"],
                "user_id_r": ["v1", "v2"],
                "match_weight": [-1.0, -1.0],
            }
        ),
        p2_b,
    )
    assert predict.compute_pool_flip_rate(con, p2_a, p2_b, threshold_weight=0.0) == (1, 0.5)

    p3_a, p3_b = tmp_path / "zkey_a.parquet", tmp_path / "zkey_b.parquet"
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["s1", "s1"],
                "source_dataset_r": ["s2", "s2"],
                "zkey_l": ["a", "b"],
                "zkey_r": ["c", "d"],
                "match_weight": [1.0, -1.0],
            }
        ),
        p3_a,
    )
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["s1", "s1"],
                "source_dataset_r": ["s2", "s2"],
                "zkey_l": ["a", "b"],
                "zkey_r": ["c", "d"],
                "match_weight": [1.0, 1.0],
            }
        ),
        p3_b,
    )
    assert predict.compute_pool_flip_rate(con, p3_a, p3_b, threshold_weight=0.0) == (1, 0.5)

    # 3. Asymmetric source_dataset_l/r presence (only curr has source_dataset_l/r)
    p4_a, p4_b = tmp_path / "asym_a.parquet", tmp_path / "asym_b.parquet"
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}), p4_a)
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["s1"],
                "source_dataset_r": ["s2"],
                "unique_id_l": ["1"],
                "unique_id_r": ["2"],
                "match_weight": [-1.0],
            }
        ),
        p4_b,
    )
    assert predict.compute_pool_flip_rate(con, p4_a, p4_b, threshold_weight=0.0) == (1, 1.0)


def test_jk_expr_default() -> None:
    import importlib

    _jk_expr = importlib.import_module("fused_engine.splink_layer.predict")._jk_expr
    res = _jk_expr(["unique_id_l", "source_dataset_l"], "l", False)
    assert "AS join_key_l" in res
    assert 'AS "join_key_l"' not in res


def test_predict_pool_flip_rate(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    import importlib

    compute_pool_flip_rate = importlib.import_module("fused_engine.splink_layer.predict").compute_pool_flip_rate
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE pool_sc (pair_id UBIGINT, match_weight DOUBLE);")
    con.execute("CREATE TABLE curr_sc (pair_id UBIGINT, match_weight DOUBLE);")
    res = compute_pool_flip_rate(con, "'pool_sc'", "'curr_sc'", 0.0, 0.0)
    assert res == (0, 0.0)


def test_tf_ast_extraction_tracing_and_view_resolution(tmp_path: Path) -> None:
    """Kill AST parquet extraction, select tracing, multi-hop cast chain, CTE, and cycle mutants in tf.py."""
    import sqlglot
    from sqlglot import exp

    extract_pq = splink_tf._extract_parquet_paths
    rp_name = "".join(["read_", "parquet"])
    assert extract_pq(exp.Anonymous(this=rp_name, expressions=[exp.Literal.string("a.parquet")])) == ["a.parquet"]
    assert extract_pq(exp.Anonymous(this="read_csv", expressions=[exp.Literal.string("a.parquet")])) is None
    assert extract_pq(exp.Anonymous(this="read_z", expressions=[exp.Literal.string("a.parquet")])) is None
    assert extract_pq(
        exp.ReadParquet(expressions=[exp.Literal.string("a.parquet"), exp.Literal.string("b.parquet")])
    ) == ["a.parquet"]
    assert (
        extract_pq(exp.ReadParquet(this=exp.Anonymous(this="other_fn", expressions=[exp.Literal.string("a.parquet")])))
        is None
    )
    assert (
        extract_pq(
            exp.ReadParquet(this=exp.Array(expressions=[exp.Literal.string("a.parquet"), exp.Literal.number(1)]))
        )
        is None
    )
    assert extract_pq(exp.ReadParquet(this=exp.Literal.number(7))) is None

    sel_no_star = cast("exp.Select", sqlglot.parse_one("SELECT a, b FROM t", read="duckdb"))
    assert splink_tf._trace_select_column(sel_no_star, "missing") == (None, None, False)
    sel_star = cast("exp.Select", sqlglot.parse_one("SELECT *, a AS target FROM t", read="duckdb"))
    assert splink_tf._trace_select_column(sel_star, "target") == ("a", None, True)
    sel_tstar = cast("exp.Select", sqlglot.parse_one("SELECT t.*, b FROM t", read="duckdb"))
    assert splink_tf._trace_select_column(sel_tstar, "other") == ("other", None, True)
    assert splink_tf._parse_simple_view_select("CREATE VIEW v AS SELECT 1 UNION ALL SELECT 2") is None
    assert splink_tf._step_parquet_view("CREATE VIEW v AS SELECT a FROM (SELECT a FROM t)", "a", []) == (
        None,
        None,
        None,
    )

    pq_file = (tmp_path / "src.parquet").resolve()
    pq.write_table(pa.table({"c0": ["a", None], "c1": [1, 2]}), pq_file)
    views_cast = {
        "v1": f"CREATE VIEW v1 AS SELECT CAST(c0 AS VARCHAR) AS c0 FROM read_parquet({sql_str(pq_file)})",
        "v2": "CREATE VIEW v2 AS SELECT CAST(c0 AS INT) AS c0 FROM v1",
        "v3": "CREATE VIEW v3 AS SELECT c0 FROM v2",
        "v4": "CREATE VIEW v4 AS SELECT c0 FROM v3",
        "v5": "CREATE VIEW v5 AS SELECT c0 FROM v4",
        "v_null": "CREATE VIEW v_null AS SELECT CAST(NULL AS VARCHAR) AS c0 FROM t",
        "v_plain": f"CREATE VIEW v_plain AS SELECT c0 FROM read_parquet({sql_str(pq_file)})",
    }
    assert splink_tf._resolve_parquet_view_target("v2", "c0", views_cast) == ([pq_file.as_posix()], "c0", "TEXT->INT")
    assert splink_tf._resolve_parquet_view_target("v4", "c0", views_cast)[0] == [pq_file.as_posix()]
    assert splink_tf._resolve_parquet_view_target("v5", "c0", views_cast) == (None, None, None)
    assert splink_tf._resolve_parquet_view_target("v_null", "c0", views_cast) == ([], None, "TEXT")
    assert splink_tf._resolve_parquet_view_target("v_plain", "c0", views_cast) == ([pq_file.as_posix()], "c0", "")

    assert splink_tf._extract_view_ref_tables(
        "WITH my_cte AS (SELECT 1 AS a) SELECT a FROM my_cte JOIN base_t ON 1=1"
    ) == ["base_t"]
    ref_sigs = splink_tf._parquet_ref_sigs([pq_file.as_posix(), str(tmp_path / "missing.parquet")], "c0")
    assert len(ref_sigs) == 2
    assert len(ref_sigs[0]) == 5
    assert ref_sigs[1][0] == "missing"


def test_tf_parquet_meta_fingerprint_and_storage_updates(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Kill parquet col_idx/null_count, nested meta write, cycle visited-union, and storage-update mutants."""
    import hashlib

    nested_meta = tmp_path / "deep" / "sub" / "tf_x.meta.json"
    splink_tf._write_tf_meta(nested_meta, "x", 2, "sig123")
    assert nested_meta.read_text(encoding="utf-8") == '{"column": "x", "num_tables": 2, "signature": "sig123"}'

    pq_file = (tmp_path / "meta.parquet").resolve()
    pq.write_table(pa.table({"c0": ["a", None], "c1": ["x", "y"]}), pq_file)
    m0 = splink_tf._parquet_file_col_meta(pq_file, "c0")
    m1 = splink_tf._parquet_file_col_meta(pq_file, "c1")
    mm = splink_tf._parquet_file_col_meta(pq_file, "absent")
    assert len(m0[4]) == 1
    assert m0[4][0][3] == 1
    assert len(m1[4]) == 1
    assert m1[4][0][3] == 0
    assert mm[4] == []

    v_missing = {"vm": f"CREATE VIEW vm AS SELECT c0 FROM read_parquet({sql_str(tmp_path / 'gone.parquet')})"}
    assert splink_tf._parquet_view_fingerprint("vm", "c0", v_missing) is None

    v_cast = {"vc": f"CREATE VIEW vc AS SELECT CAST(c0 AS VARCHAR) AS c0 FROM read_parquet({sql_str(pq_file)})"}
    fp_cast = splink_tf._parquet_view_fingerprint("vc", "c0", v_cast)
    assert fp_cast is not None
    expected_digest = hashlib.sha256(
        json.dumps({"cast": "TEXT", "files": [m0]}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert fp_cast[2] == expected_digest

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE upd_tbl (id INT, city VARCHAR); INSERT INTO upd_tbl VALUES (1, 'a'), (2, 'b');")
    con.execute("UPDATE upd_tbl SET city = 'c' WHERE id = 1")
    assert splink_tf._storage_table_has_updates(con, "upd_tbl") is True

    fake_meta_con = SimpleNamespace(
        execute=lambda _sql: SimpleNamespace(fetchall=lambda: [("t_none", None, None, None)])
    )
    assert splink_tf._load_table_meta(cast("Any", fake_meta_con)) == {"t_none": (0, 0, "")}
    fake_view_con = SimpleNamespace(
        execute=lambda _sql: SimpleNamespace(fetchall=lambda: [("v_empty", ""), ("v_ok", "SELECT 1")])
    )
    assert splink_tf._load_view_sqls(cast("Any", fake_view_con)) == {"v_ok": "SELECT 1"}

    cyc_views = {"v_cyc": "CREATE VIEW v_cyc AS SELECT 1 FROM v_cyc"}
    _, _, cyc_dig = splink_tf._complex_view_fingerprint(
        con, "v_cyc", "c0", '"c0"', cyc_views, {}, (0, 0), frozenset({"v_cyc"})
    )
    assert len(cyc_dig) == 64


def test_tf_reuse_force_multitable_and_materialize_edges(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill _view_points_to_parquet, _can_reuse_existing_tf, compute_tf_table force/multi-table, and materialize continue."""
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE t_one (city VARCHAR); INSERT INTO t_one VALUES ('A'), ('A'), ('B');")
    con.execute("CREATE TABLE t_two (city VARCHAR); INSERT INTO t_two VALUES ('B'), ('B'), ('B');")
    p1, p2 = (tmp_path / "p1.parquet").resolve(), (tmp_path / "p2.parquet").resolve()
    pq.write_table(pa.table({"city": ["A"]}), p1)
    pq.write_table(pa.table({"city": ["B"]}), p2)
    con.execute("CREATE VIEW v_no_pq AS SELECT 1 AS x")
    con.execute(f"CREATE VIEW v_two_pq AS SELECT * FROM read_parquet([{sql_str(p1)}, {sql_str(p2)}])")
    assert splink_tf._view_points_to_parquet(con, "v_no_pq", p1) is False
    assert splink_tf._view_points_to_parquet(con, "v_two_pq", p1) is False

    splink_tf.compute_tf_table(con, "t_one", "city")
    sig = splink_tf._get_inmem_sig(con, "tf_city")
    assert sig is not None
    assert splink_tf._can_reuse_existing_tf(con, "tf_city", '"tf_city"', None, "".join(list(sig))) is True
    assert splink_tf._can_reuse_existing_tf(con, "tf_city", '"tf_city"', None, "0" * 64) is False
    assert splink_tf._can_reuse_existing_tf(con, "tf_city", '"tf_city"', None, "z" * 64) is False
    assert splink_tf._can_reuse_existing_tf(con, "tf_missing_rel", '"tf_missing_rel"', None, sig) is False

    bad_dir = tmp_path / "bad_cache"
    bad_dir.mkdir()
    (bad_dir / "tf_city.parquet").write_bytes(b"not-a-parquet")
    assert splink_tf._can_reuse_existing_tf(con, "tf_city", '"tf_city"', bad_dir, sig) is False

    cdir = tmp_path / "tf_cache"
    writes = 0
    orig_copy = cast("Any", splink_tf).copy_parquet_atomic

    def _spy_copy(*a: Any, **kw: Any) -> Any:
        nonlocal writes
        writes += 1
        return orig_copy(*a, **kw)

    monkeypatch.setattr(splink_tf, "copy_parquet_atomic", _spy_copy)
    splink_tf.compute_tf_table(con, "t_one", "city", cache_dir=cdir)
    splink_tf.compute_tf_table(con, "t_one", "city", cache_dir=cdir)
    assert writes == 1
    splink_tf.compute_tf_table(con, "t_one", "city", cache_dir=cdir, force=True)
    assert writes == 2

    splink_tf.compute_tf_table(con, ["t_one", "t_two"], "city", force=True)
    rows = dict(con.execute("SELECT city, tf_city FROM tf_city").fetchall())
    assert rows["B"] == pytest.approx(4.0 / 6.0)

    writes = 0
    assert splink_tf.materialize_tf_tables(con, None, "t_one", cache_dir=cdir, columns=["bad col!", "city"]) == [
        "tf_city"
    ]
    assert splink_tf.materialize_tf_tables(con, None, "t_one", cache_dir=cdir, columns=["city"]) == ["tf_city"]
    assert writes == 0
