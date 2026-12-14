"""Unit tests for predict scoring: skinny scoring, model/settings resolution, review pool, and scored count sync."""

from __future__ import annotations

import inspect
import os
import tempfile
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
import splink.exploratory as splink_expl
from fastapi import HTTPException
from hypothesis import example, given, settings
from hypothesis import strategies as st
from splink import SettingsCreator, block_on

import fused_engine.api.routers.training as training_router
import fused_engine.predict as pred_mod
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.context import JobContext
from fused_engine.splink_layer import predict as splink_predict_mod
from fused_engine.splink_layer import training as splink_tr
from fused_engine.splink_layer.predict import compute_pool_flip_rate, create_splink_linker, score_pool_pairs
from fused_engine.storage.models import Job, ModelVersion
from fused_engine.storage.store import ProjectStore


def _sn_cmp() -> dict[str, Any]:
    return {
        "output_column_name": "surname",
        "comparison_levels": [
            {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"surname_l" = "surname_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }


def test_score_pairs_chunked_ignores_stale_slices_and_uses_skinny_flags(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify score_pairs_chunked ignores stale slice files and passes skinny scoring retention flags."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE customers (unique_id BIGINT, first_name VARCHAR, surname VARCHAR, city VARCHAR); INSERT INTO customers VALUES (1,'Alice','Smith','London'),(2,'Bob','Smith','London'),(3,'Charlie','Smith','Bristol');"
    )
    sc = SettingsCreator(
        link_type="dedupe_only",
        probability_two_random_records_match=0.01,
        comparisons=[cl.ExactMatch("first_name"), cl.ExactMatch("surname"), cl.ExactMatch("city")],
        blocking_rules_to_generate_predictions=[block_on("surname")],
    )
    lnk = create_splink_linker(con, {"customers": "customers"}, sc, tmp_path / "sc")
    bd = tmp_path / "b1d"
    act = pred_mod.block_pairs_chunked(con, "customers", bd, num_chunks=1, linker=lnk)
    (bd / "blocked_slice_99_part_1.parquet").write_bytes(act[0].read_bytes())

    # Act
    scored = pred_mod.score_pairs_chunked(
        con, bd, tmp_path / "slo", linker=lnk, threshold_match_weight=-10.0, blocked_files=act
    )

    # Assert
    assert len(scored) == 1
    assert scored[0].name == "scored_slice_1_part_1.parquet"
    assert not (tmp_path / "slo" / "scored_slice_99_part_1.parquet").exists()
    meta = pq.read_metadata(scored[0])
    assert meta.num_rows > 0
    assert {"match_weight", "match_probability"} <= set(meta.schema.names)

    calls: list[dict[str, Any]] = []
    orig_score = splink_predict_mod.score_blocked_pairs_chunk

    def _spy_score(*a: Any, **kw: Any) -> Any:
        calls.append(kw)
        return orig_score(*a, **kw)

    monkeypatch.setattr(splink_predict_mod, "score_blocked_pairs_chunk", _spy_score)
    _ = pred_mod.score_pairs_chunked(
        con, bd, tmp_path / "skinny", linker=lnk, threshold_match_weight=-8.0, blocked_files=act
    )
    assert len(calls) == 1
    assert calls[0]["retain_matching_columns"] is False
    assert calls[0]["retain_intermediate_calculation_columns"] is False


def test_score_pairs_chunked_invalidates_stale_scored_file_on_recomputed_block(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify score_pairs_chunked rescores when blocked_slice_i_part_k.parquet has a newer st_mtime_ns than scored file."""
    # Arrange
    with ProjectStore(tmp_path / "proj_mtime") as st:
        st.initialize_layout("MtimeProj")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_mtime", kind="score_full", status="running"))
            s.commit()

        bdir = tmp_path / "b_mtime"
        sdir = tmp_path / "s_mtime"
        bdir.mkdir(parents=True)
        b_path = bdir / "blocked_slice_1_part_1.parquet"
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [1.0]}), b_path)

        score_calls = 0

        def _fake_score(*_a: Any, **kw: Any) -> None:
            nonlocal score_calls
            score_calls += 1
            in_tbl = pq.read_table(kw["blocked_pairs_path"])
            pq.write_table(in_tbl, kw["output_path"])

        monkeypatch.setattr(splink_predict_mod, "score_blocked_pairs_chunk", _fake_score)
        ctx = JobContext("j_mtime", "score_full", {}, st, threading.Event())

        # Act
        out1 = pred_mod.score_pairs_chunked(
            ephemeral_duckdb_con, bdir, sdir, linker=MagicMock(), ctx=ctx, blocked_files=[b_path]
        )
        out2 = pred_mod.score_pairs_chunked(
            ephemeral_duckdb_con, bdir, sdir, linker=MagicMock(), ctx=ctx, blocked_files=[b_path]
        )

        # Assert
        assert score_calls == 1
        assert out1 == out2
        s_path = out1[0]
        assert pq.read_metadata(s_path).num_rows == 1

        pq.write_table(pa.table({"unique_id_l": [1, 3], "unique_id_r": [2, 4], "match_weight": [1.0, 2.0]}), b_path)
        newer_ns = s_path.stat().st_mtime_ns + 10_000_000
        os.utime(b_path, ns=(newer_ns, newer_ns))

        out3 = pred_mod.score_pairs_chunked(
            ephemeral_duckdb_con, bdir, sdir, linker=MagicMock(), ctx=ctx, blocked_files=[b_path]
        )
        assert score_calls == 2
        assert pq.read_metadata(out3[0]).num_rows == 2


def test_resolve_predict_model_not_found_and_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify single-session 404 when no models exist, active model fallback, and score_floor resolution."""
    # Arrange
    with ProjectStore(tmp_path / "proj_fb") as st:
        st.initialize_layout("FallbackProj")
        ctx = JobContext("j_fb", "score_full", {}, st, threading.Event())
        sess_calls = 0
        orig_get_sess = st.get_sqlite_session

        def _spy_sess() -> Any:
            nonlocal sess_calls
            sess_calls += 1
            return orig_get_sess()

        monkeypatch.setattr(st, "get_sqlite_session", _spy_sess)

        # Act & Assert: missing model
        with pytest.raises(FuseProblemError) as exc_info:
            pred_mod._resolve_predict_model(ctx, {"model_version": "1"})
        assert exc_info.value.status_code == 404
        assert exc_info.value.code == "MODEL_NOT_FOUND"
        assert sess_calls == 1
        monkeypatch.setattr(st, "get_sqlite_session", orig_get_sess)

        with st.get_sqlite_session() as s:
            s.add(
                ModelVersion(
                    version="v1",
                    kind="trained",
                    applied=True,
                    threshold_weight=-7.5,
                    settings_json={"comparisons": [_sn_cmp()]},
                )
            )
            s.commit()

        mv, mver, center, floor = pred_mod._resolve_predict_model(ctx, {"mode": "full"})
        assert mv is not None
        assert mv.version == "v1"
        assert mver == "v1"
        assert center == -7.5
        assert floor == -13.5

        with pytest.raises(FuseProblemError) as missing_exc:
            pred_mod._resolve_predict_model(ctx, {"model_version": "v999", "mode": "full"})
        assert missing_exc.value.status_code == 404
        assert missing_exc.value.code == "MODEL_NOT_FOUND"

        _, _, _, floor_pool = pred_mod._resolve_predict_model(ctx, {"mode": "pool"})
        assert floor_pool == -13.5

        _, _, _, floor_explicit = pred_mod._resolve_predict_model(ctx, {"mode": "full", "score_floor": -20.0})
        assert floor_explicit == -20.0

        _, _, _, floor_pos = pred_mod._resolve_predict_model(ctx, {"mode": "full", "threshold": 2.0})
        assert floor_pos == -4.0


def test_build_predict_settings_link_type_normalization(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify _build_predict_settings normalizes non-canonical link_type, overrides stored dedupe, and clamps 1-table to dedupe_only."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith')")
    cmp = _sn_cmp()
    rl = ["l.surname = r.surname"]
    cfg_lo = {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}], "blocking": rl, "comparisons": [cmp]}
    mv_dedupe = ModelVersion(
        version="v1",
        kind="em",
        applied=False,
        threshold_weight=-5.0,
        settings_json={
            "link_type": "dedupe_only",
            "probability_two_random_records_match": 0.05,
            "blocking_rules_to_generate_predictions": rl,
            "comparisons": [cmp],
        },
    )
    mv_link_noncanon = ModelVersion(
        version="v2",
        parent_version="v1",
        kind="labels",
        applied=True,
        threshold_weight=-5.0,
        settings_json={
            "link_type": "link_dedupe",
            "probability_two_random_records_match": 0.05,
            "blocking_rules_to_generate_predictions": rl,
            "comparisons": [cmp],
        },
    )

    # Act
    s_override = pred_mod._build_predict_settings(con, mv_dedupe, cfg_lo, "norm_a", "link_only", rl, num_tables=2)
    s_noncanon = pred_mod._build_predict_settings(
        con, mv_link_noncanon, cfg_lo, "norm_a", "link_only", rl, num_tables=2
    )
    s_clamped = pred_mod._build_predict_settings(
        con, mv_link_noncanon, {"link_mode": "dedupe_only"}, "norm_a", "dedupe_only", rl, num_tables=1
    )

    # Assert
    assert s_override["link_type"] == "link_only"
    assert s_noncanon["link_type"] == "link_and_dedupe"
    assert s_clamped["link_type"] == "dedupe_only"


def test_predict_wide_scored_tf_precedence_and_sources_unique_id_col(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify wide scored tables ignore tf_*/first_name_* before pk/join_key and _build_predict_settings honors sources[*].unique_id_col."""
    # Arrange
    con = ephemeral_duckdb_con
    pk_in = tmp_path / "wide_pk_scored.parquet"
    pk_out = tmp_path / "wide_pk_pool.parquet"
    pq.write_table(
        pa.table(
            {
                "tf_org_id_l": [0.2],
                "tf_org_id_r": [0.2],
                "first_name_l": ["Alice"],
                "first_name_r": ["Alicia"],
                "pk_l": ["k1"],
                "pk_r": ["k2"],
                "match_weight": [0.5],
            }
        ),
        pk_in,
    )

    # Act
    pred_mod.generate_review_pool(con, pk_in, pk_out, threshold_weight=0.0, boundary_width=6.0, pool_size=10, seed=42)
    pk_res = pq.read_table(pk_out)
    expected_pk = con.execute("SELECT hash('default', 'k1', 'default', 'k2')::UBIGINT").fetchone()

    # Assert
    assert expected_pk is not None
    assert pk_res.column("join_key_l").to_pylist() == ["k1"]
    assert pk_res.column("pair_id").to_pylist() == [expected_pk[0]]

    jk_in = tmp_path / "wide_jk_scored.parquet"
    jk_out = tmp_path / "wide_jk_pool.parquet"
    pq.write_table(
        pa.table(
            {
                "tf_org_id_l": [0.2],
                "tf_org_id_r": [0.2],
                "first_name_l": ["Bob"],
                "first_name_r": ["Bobby"],
                "join_key_l": ["jk1"],
                "join_key_r": ["jk2"],
                "match_weight": [0.5],
            }
        ),
        jk_in,
    )
    pred_mod.generate_review_pool(con, jk_in, jk_out, threshold_weight=0.0, boundary_width=6.0, pool_size=10, seed=42)
    expected_jk = con.execute("SELECT hash('default', 'jk1', 'default', 'jk2')::UBIGINT").fetchone()
    assert expected_jk is not None
    assert pq.read_table(jk_out).column("pair_id").to_pylist() == [expected_jk[0]]

    con.execute("CREATE TABLE src_custom (__row BIGINT, custom_pk VARCHAR, surname VARCHAR)")
    cfg = {"sources": [{"name": "custom", "unique_id_col": "custom_pk"}], "comparisons": [_sn_cmp()]}
    sdict = pred_mod._build_predict_settings(con, None, cfg, "src_custom", "dedupe_only", ["l.surname = r.surname"])
    assert sdict["unique_id_column_name"] == "custom_pk"


def test_generate_review_pool_single_pass_and_escaped_identifiers(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify generate_review_pool uses single-pass reservoir without band_sample_size and escapes quoted column names."""
    # Arrange
    assert "band_sample_size" not in inspect.signature(pred_mod.generate_review_pool).parameters
    in_pq = tmp_path / "quoted_scored.parquet"
    out_pq = tmp_path / "quoted_pool.parquet"
    tbl = pa.table(
        {"unique_id_l": ["1", "2"], "unique_id_r": ["3", "4"], "match_weight": [1.0, 20.0], 'col"q': ["a", "b"]}
    )
    pq.write_table(tbl, in_pq)

    # Act
    pred_mod.generate_review_pool(
        ephemeral_duckdb_con, in_pq, out_pq, threshold_weight=0.0, boundary_width=6.0, pool_size=10, seed=42
    )
    res_tbl = pq.read_table(out_pq)

    # Assert
    assert res_tbl.num_rows == 1
    assert {"pair_id", 'col"q', "match_probability"} <= set(res_tbl.schema.names)


def test_generate_review_pool_id_l_r_scored_inputs(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify generate_review_pool resolves id_l/id_r and custom <base>_l/<base>_r scored inputs before join_key."""
    # Arrange
    con = ephemeral_duckdb_con
    id_in = tmp_path / "id_scored.parquet"
    id_out = tmp_path / "id_pool.parquet"
    pq.write_table(pa.table({"id_l": [1, 2], "id_r": [3, 4], "match_weight": [1.0, 20.0]}), id_in)

    # Act
    pred_mod.generate_review_pool(con, id_in, id_out, threshold_weight=0.0, boundary_width=6.0, pool_size=10, seed=42)
    res = pq.read_table(id_out)

    # Assert
    assert res.num_rows == 1
    assert {"id_l", "id_r", "join_key_l", "join_key_r", "pair_id"} <= set(res.schema.names)
    assert res.column("join_key_l").to_pylist() == [1]

    pid_in = tmp_path / "pid_scored.parquet"
    pid_out = tmp_path / "pid_pool.parquet"
    pq.write_table(
        pa.table(
            {
                "person_id_l": ["p1"],
                "person_id_r": ["p2"],
                "join_key_l": ["jk1"],
                "join_key_r": ["jk2"],
                "match_weight": [0.5],
            }
        ),
        pid_in,
    )
    pred_mod.generate_review_pool(con, pid_in, pid_out, threshold_weight=0.0, boundary_width=6.0, pool_size=10, seed=42)
    expected_pid = con.execute("SELECT hash('default', 'p1', 'default', 'p2')::UBIGINT").fetchone()
    assert expected_pid is not None
    assert pq.read_table(pid_out).column("pair_id").to_pylist() == [expected_pid[0]]


def test_multi_source_custom_pk_pool_aliases_unique_id_and_preserves_flip_rate(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify multi-source custom_pk_l/r pool aliases unique_id_l/r, hashes raw custom_pk into pair_id, and matches flip rate."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE src_a (custom_pk VARCHAR, surname VARCHAR); INSERT INTO src_a VALUES ('pk1', 'Smith'); CREATE TABLE src_b (custom_pk VARCHAR, surname VARCHAR); INSERT INTO src_b VALUES ('pk2', 'Smith');"
    )
    scored_pq = tmp_path / "ms_scored.parquet"
    pool_v1 = tmp_path / "ms_pool_v1.parquet"
    pool_v2 = tmp_path / "ms_pool_v2.parquet"
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["src_a"],
                "custom_pk_l": ["pk1"],
                "source_dataset_r": ["src_b"],
                "custom_pk_r": ["pk2"],
                "surname_l": ["Smith"],
                "surname_r": ["Smith"],
                "match_weight": [-1.5],
            }
        ),
        scored_pq,
    )

    # Act
    pred_mod.generate_review_pool(
        con,
        scored_pq,
        pool_v1,
        threshold_weight=0.0,
        boundary_width=6.0,
        pool_size=10,
        seed=42,
        preferred_uid="custom_pk",
    )
    res_v1 = pq.read_table(pool_v1)
    expected_pid = con.execute("SELECT hash('a', 'pk1', 'b', 'pk2')::UBIGINT").fetchone()

    # Assert
    assert expected_pid is not None
    assert res_v1.column("unique_id_l").to_pylist() == ["pk1"]
    assert res_v1.column("unique_id_r").to_pylist() == ["pk2"]
    assert res_v1.column("join_key_l").to_pylist() == ["src_a-__-pk1"]
    assert res_v1.column("pair_id").to_pylist() == [expected_pid[0]]

    cmp_match = {
        "output_column_name": "surname",
        "comparison_levels": [
            {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"surname_l" = "surname_r"', "m_probability": 0.99, "u_probability": 0.01},
            {"sql_condition": "ELSE", "m_probability": 0.01, "u_probability": 0.99},
        ],
    }
    lnk = create_splink_linker(
        con,
        {"src_a": "src_a", "src_b": "src_b"},
        {
            "link_type": "link_only",
            "probability_two_random_records_match": 0.5,
            "unique_id_column_name": "custom_pk",
            "blocking_rules_to_generate_predictions": ["l.surname = r.surname"],
            "comparisons": [cmp_match],
        },
        tmp_path / "lnk_ms",
        validate_settings=False,
    )
    score_pool_pairs(lnk, pool_v1, pool_v2, threshold_match_weight=None, overwrite=True)
    assert compute_pool_flip_rate(con, pool_v1, pool_v2, threshold_weight=0.0) == (1, 1.0)


def test_generate_review_pool_uppercase_columns_and_empty_inputs(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify generate_review_pool resolves uppercase source_dataset/pair_id/match_weight columns and empty/0-row inputs."""
    # Arrange
    con = ephemeral_duckdb_con
    up_in = tmp_path / "upper_scored.parquet"
    up_out = tmp_path / "upper_pool.parquet"
    pq.write_table(
        pa.table(
            {
                "SOURCE_DATASET_L": ["src_a"],
                "UNIQUE_ID_L": ["u1"],
                "SOURCE_DATASET_R": ["src_b"],
                "UNIQUE_ID_R": ["u2"],
                "MATCH_WEIGHT": [1.25],
            }
        ),
        up_in,
    )

    # Act
    pred_mod.generate_review_pool(con, up_in, up_out, threshold_weight=0.0, boundary_width=6.0, pool_size=10, seed=42)
    up_res = pq.read_table(up_out)
    expected_pid = con.execute("SELECT hash('a', 'u1', 'b', 'u2')::UBIGINT").fetchone()

    # Assert
    assert expected_pid is not None
    assert up_res.column("join_key_l").to_pylist() == ["src_a-__-u1"]
    assert up_res.column("pair_id").to_pylist() == [expected_pid[0]]

    up_pid_in = tmp_path / "upper_pid_scored.parquet"
    up_pid_out = tmp_path / "upper_pid_pool.parquet"
    pq.write_table(
        pa.table(
            {
                "SOURCE_DATASET_L": ["src_a"],
                "UNIQUE_ID_L": ["u1"],
                "SOURCE_DATASET_R": ["src_b"],
                "UNIQUE_ID_R": ["u2"],
                "MATCH_WEIGHT": [1.25],
                "PAIR_ID": pa.array([777], type=pa.uint64()),
            }
        ),
        up_pid_in,
    )
    pred_mod.generate_review_pool(
        con, up_pid_in, up_pid_out, threshold_weight=0.0, boundary_width=6.0, pool_size=10, seed=42
    )
    up_pid_res = pq.read_table(up_pid_out)
    assert [c.lower() for c in up_pid_res.schema.names].count("pair_id") == 1
    assert up_pid_res.column("PAIR_ID").to_pylist() == [777]

    empty_dir = tmp_path / "empty_scored_dir"
    empty_dir.mkdir()
    emp_dir_out = pred_mod.generate_review_pool(con, empty_dir, tmp_path / "empty_dir_pool.parquet")
    emp_dir_tbl = pq.read_table(emp_dir_out)
    assert emp_dir_tbl.num_rows == 0
    assert set(emp_dir_tbl.schema.names) == {
        "join_key_l",
        "join_key_r",
        "match_key",
        "match_weight",
        "match_probability",
        "pair_id",
    }

    zero_in = tmp_path / "zero_rows.parquet"
    zero_out = tmp_path / "zero_rows_pool.parquet"
    zero_cap_out = tmp_path / "zero_cap_pool.parquet"
    pq.write_table(
        pa.table(
            {
                "JOIN_KEY_L": pa.array([], type=pa.int64()),
                "JOIN_KEY_R": pa.array([], type=pa.int64()),
                "MATCH_WEIGHT": pa.array([], type=pa.float64()),
                "PAIR_ID": pa.array([], type=pa.uint64()),
                "extra_col": pa.array([], type=pa.string()),
            }
        ),
        zero_in,
    )
    pred_mod.generate_review_pool(con, zero_in, zero_out)
    zero_tbl = pq.read_table(zero_out)
    assert zero_tbl.num_rows == 0
    assert "extra_col" in zero_tbl.schema.names
    assert [c.lower() for c in zero_tbl.schema.names].count("pair_id") == 1

    pred_mod.generate_review_pool(con, up_in, zero_cap_out, pool_size=0)
    assert pq.read_table(zero_cap_out).num_rows == 0


def test_generate_review_pool_negative_seed_normalizes_for_repeatable(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify generate_review_pool normalizes negative seeds so REPEATABLE does not fail with ParserException."""
    # Arrange
    in_pq = tmp_path / "neg_seed_in.parquet"
    out_neg = tmp_path / "neg_seed_pool.parquet"
    out_pos = tmp_path / "pos_seed_pool.parquet"
    pq.write_table(
        pa.table({"unique_id_l": [1, 2, 3], "unique_id_r": [4, 5, 6], "match_weight": [0.5, 1.0, -0.5]}), in_pq
    )

    # Act
    pred_mod.generate_review_pool(
        ephemeral_duckdb_con, in_pq, out_neg, threshold_weight=0.0, boundary_width=6.0, pool_size=2, seed=-42
    )
    pred_mod.generate_review_pool(
        ephemeral_duckdb_con, in_pq, out_pos, threshold_weight=0.0, boundary_width=6.0, pool_size=2, seed=42
    )

    # Assert
    assert pq.read_table(out_neg).column("pair_id").to_pylist() == pq.read_table(out_pos).column("pair_id").to_pylist()


def test_pool_mode_rescores_existing_pool_without_full_reblock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify mode='pool' rescores existing review_pool_<prev>.parquet without re-blocking/scoring full dataset."""
    # Arrange
    with ProjectStore(tmp_path / "proj_pool_re") as st:
        st.initialize_layout("PoolRescore")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1,'Smith'),(2,'Smith'),(3,'Jones')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jf", kind="score_full", status="running"),
                    Job(id="jp2", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=0.0, settings_json=mvc),
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json=mvc,
                    ),
                ]
            )
            s.commit()

        pred_mod.run_predict_job(
            JobContext(
                "jf",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (1,)
        assert st.get_table_count("scored_pairs") == 1
        assert st.get_table_counts().get("scored_pairs") == 1
        st.update_table_count("scored_pairs", 1)
        bhash = pred_mod.compute_blocking_hash(con, {"norm_c": "norm_c"}, rl)
        pdir = st.project_dir / "pairs" / bhash / "pool"
        v1_pool = pdir / "review_pool_v1.parquet"
        assert v1_pool.is_file()
        pq.write_table(
            pa.table(
                {
                    "match_key": ["0", "0"],
                    "unique_id_l": [1, 1],
                    "unique_id_r": [2, 3],
                    "source_dataset_l": ["norm_c", "norm_c"],
                    "source_dataset_r": ["norm_c", "norm_c"],
                    "match_weight": [2.0, -25.0],
                    "match_probability": [0.8, 0.01],
                }
            ),
            v1_pool,
        )
        pred_mod.write_pool_link_type(v1_pool, "dedupe_only", seed=42)

        monkeypatch.setattr(
            pred_mod,
            "block_pairs_chunked",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("block_pairs_chunked should not run")),
        )
        monkeypatch.setattr(
            pred_mod,
            "score_pairs_chunked",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("score_pairs_chunked should not run")),
        )

        # Act
        pred_mod.run_predict_job(
            JobContext(
                "jp2", "score_pool", {"mode": "pool", "model_version": "v2", "pool_size": 100}, st, threading.Event()
            )
        )

        # Assert
        v2_pool = pdir / "review_pool_v2.parquet"
        assert v2_pool.is_file()
        assert pq.read_metadata(v2_pool).num_rows == 2
        assert st.get_table_count("scored_pairs") == 1
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (1,)


@pytest.mark.parametrize(("disk_ver", "active_ver"), [("v1", "v0001"), ("v0001", "v1")])
def test_restore_scored_pairs_count_matches_padded_and_unpadded_versions(
    disk_ver: str, active_ver: str, tmp_path: Path
) -> None:
    """Verify _restore_scored_pairs_count resolves v1 <-> v0001 padding alongside v2 on disk."""
    # Arrange
    with ProjectStore(tmp_path / f"pad_cnt_{disk_ver}_{active_ver}") as st:
        st.initialize_layout("PadCount")
        bhash = "bhash_pad"
        for ver, nrows in ((disk_ver, 2), ("v2", 5)):
            sdir = st.pairs_dir / bhash / "scored" / ver
            sdir.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                pa.table(
                    {
                        "unique_id_l": list(range(nrows)),
                        "unique_id_r": list(range(10, 10 + nrows)),
                        "match_weight": [1.0] * nrows,
                    }
                ),
                sdir / "part.parquet",
            )
        st.write_config({**st.read_config(), "active_model_version": active_ver, "active_blocking_hash": bhash})
        st.hydrate_views()
        assert st.get_table_count("scored_pairs") is None

        # Act
        ctx = JobContext("j_pad", "score_full", {}, st, threading.Event())
        pred_mod._restore_scored_pairs_count(ctx, st.project_dir, bhash, st.read_config())

        # Assert
        assert st.get_table_count("scored_pairs") == 2
        assert st.get_table_counts().get("scored_pairs") == 2
        assert st.get_duckdb_connection().execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (2,)


def test_run_predict_job_scored_pairs_count_matches_active_model_view(tmp_path: Path) -> None:
    """Verify run_predict_job syncs table_counts_json['scored_pairs'] to active_model_version view rather than non-active mver."""
    # Arrange
    with ProjectStore(tmp_path / "proj_cnt_sync") as st:
        st.initialize_layout("CountSync")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Smith'), (4, 'Jones')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        st.write_config({"blocking": rl, "comparisons": [cmp], "active_model_version": "v2"})
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jc_v1_a", kind="score_full", status="running"),
                    Job(id="jc_v2", kind="score_full", status="running"),
                    Job(id="jc_v1_b", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=-15.0, settings_json=mvc),
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json=mvc,
                    ),
                ]
            )
            s.commit()

        # Act & Assert
        pred_mod.run_predict_job(
            JobContext(
                "jc_v1_a",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "score_floor": -50.0},
                st,
                threading.Event(),
            )
        )
        assert st.get_table_count("scored_pairs") is None
        assert "scored_pairs" not in st.get_table_counts()

        pred_mod.run_predict_job(
            JobContext(
                "jc_v2",
                "score_full",
                {"mode": "full", "model_version": "v2", "num_chunks": 1, "score_floor": 100.0},
                st,
                threading.Event(),
            )
        )
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (0,)
        assert st.get_table_count("scored_pairs") == 0

        pred_mod.run_predict_job(
            JobContext(
                "jc_v1_b",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "score_floor": -50.0},
                st,
                threading.Event(),
            )
        )
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (0,)
        assert st.get_table_count("scored_pairs") == 0


def test_profile_column_chart_prunes_unused_columns_and_rejects_empty_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify column-pruned sampling and row_count=0 empty check in generate_splink_profile_column_chart."""
    # Arrange
    with duckdb.connect(":memory:") as pcon:
        rows_sql = ", ".join(f"({i}, 'Name{i % 5}', 'Sur{i % 3}', 'Unused{i}')" for i in range(1, 25))
        pcon.execute(
            f"CREATE TABLE prof_wide (unique_id INT, first_name VARCHAR, surname VARCHAR, unused_col VARCHAR); INSERT INTO prof_wide VALUES {rows_sql}"
        )
        sampled_cols: list[list[str]] = []
        orig_prof = splink_expl.profile_columns

        def _spy_prof(sdf: Any, **kw: Any) -> Any:
            sampled_cols.append([str(r[0]) for r in pcon.execute(f"DESCRIBE {sdf.physical_name}").fetchall()])
            return orig_prof(sdf, **kw)

        monkeypatch.setattr(splink_expl, "profile_columns", _spy_prof)

        # Act
        spec = splink_tr.generate_splink_profile_column_chart(
            pcon, "prof_wide", "substr(first_name, 1, 3)", max_rows=10, row_count=24
        )

        # Assert
        vconcat = spec.get("vconcat")
        assert isinstance(vconcat, list)
        assert len(vconcat) > 0
        assert sampled_cols == [["first_name"]]
        with pytest.raises(ValueError, match="is empty"):
            splink_tr.generate_splink_profile_column_chart(pcon, "prof_wide", "first_name", row_count=0)


def test_training_router_active_job_guard_blocks_model_mutations(tmp_path: Path) -> None:
    """Verify 409 active-job guard on delete_model, activate_model, and rollback_model for running and queued jobs."""
    # Arrange
    with ProjectStore(tmp_path / "proj_guard") as st_tr:
        st_tr.initialize_layout("ModelGuard")
        with st_tr.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_blk_run", kind="score_full", status="running"),
                    ModelVersion(version="v10", kind="em", applied=False),
                ]
            )
            s.commit()

        # Act & Assert
        for fn in (
            lambda: training_router.delete_model("v10", store=st_tr),
            lambda: training_router.activate_model("v10", store=st_tr),
            lambda: training_router.rollback_model("v10", store=st_tr),
        ):
            with pytest.raises(HTTPException) as exc_409:
                fn()
            assert exc_409.value.status_code == 409

        with st_tr.get_sqlite_session() as s:
            if (j_blk := s.get(Job, "j_blk_run")) is not None:
                j_blk.status = "queued"
            s.commit()
        with pytest.raises(HTTPException) as exc_q:
            training_router.delete_model("v10", store=st_tr)
        assert exc_q.value.status_code == 409

        with st_tr.get_sqlite_session() as s:
            if (j_row := s.get(Job, "j_blk_run")) is not None:
                j_row.status = "done"
            s.commit()
        assert training_router.delete_model("v10", store=st_tr).model_dump() == {"status": "deleted", "version": "v10"}


def test_count_comparisons_and_preflight_use_project_seed_and_hit_blocking_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify count_comparisons and estimate_predict_resources resolve cfg['seed'] from store and hit blocking_cache when seed != 42."""
    import fused_engine.blocking as blk_mod

    with ProjectStore(tmp_path / "proj_blk_seed") as st:
        st.initialize_layout("BlkSeedProj")
        st.write_config({**st.read_config(), "seed": 777})
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE src_bs (unique_id BIGINT, surname VARCHAR); INSERT INTO src_bs VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones')"
        )
        rule = 'l."surname" = r."surname"'

        warm = blk_mod.count_comparisons(
            con, {"bs": "src_bs"}, [rule], record_sample_proportion=0.2, seed=777, store=st
        )
        assert len(warm) == 1
        assert warm[0].pair_count == 1

        monkeypatch.setattr(
            blk_mod,
            "count_splink_comparisons_from_blocking_rules",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("expected blocking_cache hit")),
        )
        cached_cnt = blk_mod.count_comparisons(con, {"bs": "src_bs"}, [rule], record_sample_proportion=0.2, store=st)
        assert cached_cnt[0].pair_count == 1

        est = pred_mod.estimate_predict_resources(con, {"bs": "src_bs"}, [rule], sample_fraction=0.2, store=st)
        assert est.estimated_pairs == 1


def test_pool_mode_resamples_when_project_seed_changes_and_parses_legacy_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify .link_type encodes <mode>|<seed>, treats legacy <mode> as seed 42, and resamples mode='pool' when cfg['seed'] changes."""
    with ProjectStore(tmp_path / "proj_pool_seed") as st:
        st.initialize_layout("PoolSeedGuard")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1,'Smith'),(2,'Smith'),(3,'Smith'),(4,'Smith')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        st.write_config({"blocking": rl, "comparisons": [cmp], "seed": 42})
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_ps_1", kind="score_full", status="running"),
                    Job(id="j_ps_2", kind="score_pool", status="running"),
                    Job(id="j_ps_3", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=0.0, settings_json=mvc),
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=False,
                        threshold_weight=0.0,
                        settings_json=mvc,
                    ),
                    ModelVersion(
                        version="v3",
                        parent_version="v2",
                        kind="labels",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json=mvc,
                    ),
                ]
            )
            s.commit()

        pred_mod.run_predict_job(
            JobContext(
                "j_ps_1",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "pool_size": 2, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        bhash = pred_mod.compute_blocking_hash(con, {"norm_c": "norm_c"}, rl)
        pdir = st.project_dir / "pairs" / bhash / "pool"
        from fused_engine.predict.pool import read_pool_link_type

        p1_pq = pdir / "review_pool_v1.parquet"
        assert read_pool_link_type(p1_pq) == ("dedupe_only", 42)
        assert not p1_pq.with_suffix(".link_type").exists()

        # Strip Parquet schema metadata and place a legacy .link_type sidecar to verify legacy seed=42 fallback
        pq.write_table(pq.read_table(p1_pq).replace_schema_metadata({}), p1_pq)
        (pdir / "review_pool_v1.link_type").write_text("dedupe_only", encoding="utf-8")
        orig_block = pred_mod.block_pairs_chunked
        monkeypatch.setattr(
            pred_mod,
            "block_pairs_chunked",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("legacy seed 42 pool should fast-path rescore")),
        )
        pred_mod.run_predict_job(
            JobContext(
                "j_ps_2", "score_pool", {"mode": "pool", "model_version": "v2", "pool_size": 2}, st, threading.Event()
            )
        )
        assert read_pool_link_type(pdir / "review_pool_v2.parquet") == ("dedupe_only", 42)
        assert not (pdir / "review_pool_v2.link_type").exists()

        monkeypatch.setattr(pred_mod, "block_pairs_chunked", orig_block)
        reblocked = 0

        def _spy_block(*a: Any, **kw: Any) -> list[Path]:
            nonlocal reblocked
            reblocked += 1
            return orig_block(*a, **kw)

        monkeypatch.setattr(pred_mod, "block_pairs_chunked", _spy_block)
        st.write_config({**st.read_config(), "seed": 999})
        pred_mod.run_predict_job(
            JobContext(
                "j_ps_3",
                "score_pool",
                {"mode": "pool", "model_version": "v3", "num_chunks": 1, "pool_size": 2, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        assert reblocked == 1
        assert read_pool_link_type(pdir / "review_pool_v3.parquet") == ("dedupe_only", 999)
        assert not (pdir / "review_pool_v3.link_type").exists()


def test_single_source_pool_rescore_canonical_pair_id_and_left_join_flips(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify #6 bare single-source join_key + canonical pair_id and #7-partB LEFT JOIN flip rate."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE norm_int (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_int VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones'); "
        "CREATE TABLE norm_str (unique_id VARCHAR, surname VARCHAR); INSERT INTO norm_str VALUES ('u1', 'Smith'), ('u2', 'Smith');"
    )
    sc_int = tmp_path / "sc_int.parquet"
    p_int_v1 = tmp_path / "p_int_v1.parquet"
    p_int_v2 = tmp_path / "p_int_v2.parquet"
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["norm_int"],
                "unique_id_l": [2],
                "source_dataset_r": ["norm_int"],
                "unique_id_r": [1],
                "match_weight": [-1.0],
            }
        ),
        sc_int,
    )
    pred_mod.generate_review_pool(con, sc_int, p_int_v1, threshold_weight=0.0, pool_size=10, seed=42)
    t_int_v1 = pq.read_table(p_int_v1)
    assert t_int_v1.column("join_key_l").to_pylist() == [2]
    cfg_dedupe = {
        "link_type": "dedupe_only",
        "probability_two_random_records_match": 0.5,
        "comparisons": [_sn_cmp()],
        "blocking_rules_to_generate_predictions": ["l.surname = r.surname"],
    }
    lnk_int = create_splink_linker(con, {"norm_int": "norm_int"}, cfg_dedupe, tmp_path / "li", validate_settings=False)
    score_pool_pairs(lnk_int, p_int_v1, p_int_v2, threshold_match_weight=None)
    assert pq.read_table(p_int_v2).column("pair_id").to_pylist() == t_int_v1.column("pair_id").to_pylist()
    assert compute_pool_flip_rate(con, p_int_v1, p_int_v2, threshold_weight=0.0) == (1, 1.0)

    sc_str = tmp_path / "sc_str.parquet"
    p_str_v1 = tmp_path / "p_str_v1.parquet"
    p_str_v2 = tmp_path / "p_str_v2.parquet"
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["norm_str"],
                "unique_id_l": ["u2"],
                "source_dataset_r": ["norm_str"],
                "unique_id_r": ["u1"],
                "match_weight": [-1.0],
            }
        ),
        sc_str,
    )
    pred_mod.generate_review_pool(con, sc_str, p_str_v1, threshold_weight=0.0, pool_size=10, seed=42)
    lnk_str = create_splink_linker(con, {"norm_str": "norm_str"}, cfg_dedupe, tmp_path / "ls", validate_settings=False)
    score_pool_pairs(lnk_str, p_str_v1, p_str_v2, threshold_match_weight=None)
    assert compute_pool_flip_rate(con, p_str_v1, p_str_v2, threshold_weight=0.0) == (1, 1.0)

    sw_a = tmp_path / "sw_a.parquet"
    sw_b = tmp_path / "sw_b.parquet"
    pa_out = tmp_path / "pa_out.parquet"
    pb_out = tmp_path / "pb_out.parquet"
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["norm_alpha"],
                "unique_id_l": ["10"],
                "source_dataset_r": ["input_beta"],
                "unique_id_r": ["20"],
                "match_weight": [1.0],
            }
        ),
        sw_a,
    )
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["BETA"],
                "unique_id_l": ["20"],
                "source_dataset_r": ["src_alpha"],
                "unique_id_r": ["10"],
                "match_weight": [-1.0],
            }
        ),
        sw_b,
    )
    pred_mod.generate_review_pool(con, sw_a, pa_out, threshold_weight=0.0, pool_size=10, seed=42)
    pred_mod.generate_review_pool(con, sw_b, pb_out, threshold_weight=0.0, pool_size=10, seed=42)
    assert pq.read_table(pa_out).column("pair_id").to_pylist() == pq.read_table(pb_out).column("pair_id").to_pylist()
    assert compute_pool_flip_rate(con, pa_out, pb_out, threshold_weight=0.0) == (1, 1.0)

    prev_lj = tmp_path / "prev_lj.parquet"
    curr_lj = tmp_path / "curr_lj.parquet"
    curr_empty = tmp_path / "curr_empty.parquet"
    pq.write_table(pa.table({"pair_id": pa.array([1, 2], type=pa.uint64()), "match_weight": [2.0, -2.0]}), prev_lj)
    pq.write_table(pa.table({"pair_id": pa.array([2], type=pa.uint64()), "match_weight": [-2.0]}), curr_lj)
    pq.write_table(
        pa.table({"pair_id": pa.array([], type=pa.uint64()), "match_weight": pa.array([], type=pa.float64())}),
        curr_empty,
    )
    assert compute_pool_flip_rate(con, prev_lj, curr_lj, threshold_weight=0.0) == (1, 0.5)
    assert compute_pool_flip_rate(con, prev_lj, curr_empty, threshold_weight=0.0) == (1, 0.5)


def test_predict_job_full_mode_retains_pool_floor_and_negative_center(tmp_path: Path) -> None:
    """Verify #15 full mode retains [-6, -4) pairs for pool and passes threshold_weight=center unconditionally when center <= -8."""
    with ProjectStore(tmp_path / "proj_floor_band") as st:
        st.initialize_layout("FloorBand")
        scon = st.get_duckdb_connection()
        scon.execute(
            "CREATE TABLE norm_f (unique_id BIGINT, fn VARCHAR, sn VARCHAR); INSERT INTO norm_f VALUES (1, 'A', 'S'), (2, 'B', 'S'), (3, 'A', 'S');"
        )
        cmp_fn = {
            "output_column_name": "fn",
            "comparison_levels": [
                {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
                {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.95, "u_probability": 0.05},
                {"sql_condition": "ELSE", "m_probability": 0.05, "u_probability": 0.95},
            ],
        }
        mvc_0 = {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": 0.35,
            "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
            "comparisons": [cmp_fn],
        }
        mvc_neg = {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": 0.01,
            "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
            "comparisons": [cmp_fn],
        }
        st.write_config({"blocking": ["l.sn = r.sn"], "comparisons": [cmp_fn]})
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jf0", kind="score_full", status="running"),
                    Job(id="jf_neg", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json=mvc_0),
                    ModelVersion(version="v2", kind="em", applied=False, threshold_weight=-8.5, settings_json=mvc_neg),
                ]
            )
            s.commit()
        pred_mod.run_predict_job(
            JobContext(
                "jf0", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1}, st, threading.Event()
            )
        )
        bhash = pred_mod.compute_blocking_hash(scon, {"norm_f": "norm_f"}, ["l.sn = r.sn"])
        p_v1 = pq.read_table(st.project_dir / "pairs" / bhash / "pool" / "review_pool_v1.parquet")
        assert any(-6.0 <= float(w) < -4.0 for w in p_v1.column("match_weight").to_pylist())

        pred_mod.run_predict_job(
            JobContext(
                "jf_neg", "score_full", {"mode": "full", "model_version": "v2", "num_chunks": 1}, st, threading.Event()
            )
        )
        p_v2 = pq.read_table(st.project_dir / "pairs" / bhash / "pool" / "review_pool_v2.parquet")
        assert all(-14.5 <= float(w) <= -2.5 for w in p_v2.column("match_weight").to_pylist())
        assert p_v2.num_rows == 2


def test_part_sort_key_and_resolve_scored_paths_variants(tmp_path: Path) -> None:
    """Verify _part_sort_key ordering across slice/part formats and _resolve_scored_paths error/glob paths."""
    # Arrange
    names = [
        "beta.parquet",
        "foo_part_10.parquet",
        "blocked_slice_10_part_1.parquet",
        "blocked_slice_2_part_10.parquet",
        "scored_slice_2_part_2.parquet",
        "foo_part_2.parquet",
        "alpha.parquet",
    ]

    # Act
    ordered = [p.name for p in sorted((tmp_path / n for n in names), key=pred_mod._part_sort_key)]

    # Assert
    assert ordered == [
        "alpha.parquet",
        "beta.parquet",
        "foo_part_2.parquet",
        "foo_part_10.parquet",
        "scored_slice_2_part_2.parquet",
        "blocked_slice_2_part_10.parquet",
        "blocked_slice_10_part_1.parquet",
    ]

    f1 = tmp_path / "scored_slice_1_part_2.parquet"
    f2 = tmp_path / "scored_slice_1_part_10.parquet"
    tmp_ignored = tmp_path / "scored_slice_1_part_99.tmp_abc.parquet"
    pq.write_table(pa.table({"match_weight": [1.0]}), f1)
    pq.write_table(pa.table({"match_weight": [2.0]}), f2)
    tmp_ignored.write_bytes(b"not-parquet")

    assert [p.name for p in pred_mod._resolve_scored_paths(tmp_path)] == [
        "scored_slice_1_part_2.parquet",
        "scored_slice_1_part_10.parquet",
    ]
    assert [p.name for p in pred_mod._resolve_scored_paths(str(tmp_path / "scored_slice_1_part_?.parquet"))] == [
        "scored_slice_1_part_2.parquet"
    ]
    with pytest.raises(FileNotFoundError, match="does not exist"):
        pred_mod._resolve_scored_paths([f1, tmp_path / "missing.parquet"])
    with pytest.raises(FileNotFoundError, match="does not exist"):
        pred_mod._resolve_scored_paths(tmp_path / "no_such_dir")
    with pytest.raises(TypeError, match="Unsupported scored_dir_or_files"):
        pred_mod._resolve_scored_paths(123)  # type: ignore[arg-type]


def test_generate_review_pool_validation_and_boundary_cases(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify generate_review_pool validation errors, same-source inference, boundary_width, and pool_size cap."""
    # Arrange
    con = ephemeral_duckdb_con
    bad_ext = tmp_path / "out.csv"
    no_mw = tmp_path / "no_mw.parquet"
    no_uid = tmp_path / "no_uid.parquet"
    same_src = tmp_path / "same_src.parquet"
    pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2]}), no_mw)
    pq.write_table(pa.table({"match_weight": [1.0], "col_a": [1]}), no_uid)
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["a"] * 5,
                "source_dataset_r": ["a"] * 5,
                "unique_id_l": [1, 2, 3, 4, 5],
                "unique_id_r": [6, 7, 8, 9, 10],
                "match_weight": [-1.0, 2.0, 3.0, 5.0, 5.01],
            }
        ),
        same_src,
    )

    # Act & Assert: validation guards
    with pytest.raises(ValueError, match=r"must end with '\.parquet'"):
        pred_mod.generate_review_pool(con, same_src, bad_ext)
    with pytest.raises(ValueError, match="match_weight"):
        pred_mod.generate_review_pool(con, no_mw, tmp_path / "o1.parquet")
    with pytest.raises(ValueError, match="unique_id_l"):
        pred_mod.generate_review_pool(con, no_uid, tmp_path / "o2.parquet")

    # Act & Assert: same-source inference uses bare join_key, boundary_width inclusive, pool_size cap
    out_same = tmp_path / "out_same.parquet"
    pred_mod.generate_review_pool(
        con, same_src, out_same, threshold_weight=2.0, boundary_width=3.0, pool_size=10, seed=42
    )
    t_same = pq.read_table(out_same)
    assert t_same.column("unique_id_l").to_pylist() == [1, 2, 3, 4]
    assert t_same.column("join_key_l").to_pylist() == [1, 2, 3, 4]

    out_cap = tmp_path / "out_cap.parquet"
    pred_mod.generate_review_pool(
        con, same_src, out_cap, threshold_weight=2.0, boundary_width=3.0, pool_size=2, seed=42
    )
    assert pq.read_table(out_cap).num_rows == 2

    # Missing source_dataset_l -> single-source inference False
    one_src = tmp_path / "one_src.parquet"
    out_one = tmp_path / "out_one.parquet"
    pq.write_table(
        pa.table({"source_dataset_r": ["b"], "unique_id_l": [1], "unique_id_r": [2], "match_weight": [0.0]}), one_src
    )
    pred_mod.generate_review_pool(con, one_src, out_one, threshold_weight=0.0, pool_size=5)
    assert pq.read_table(out_one).column("join_key_l").to_pylist() == [1]


def test_score_pairs_chunked_inputs_legacy_ckpt_and_defaults(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify score_pairs_chunked linker guard, empty dir, single file, default threshold, and legacy score checkpoint."""
    # Arrange
    con = ephemeral_duckdb_con
    with pytest.raises(ValueError, match="Splink Linker is required"):
        pred_mod.score_pairs_chunked(con, tmp_path, tmp_path / "s_no", linker=None)

    with ProjectStore(tmp_path / "proj_sc_edge") as st:
        st.initialize_layout("ScoreEdge")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_sc", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("j_sc", "score_full", {}, st, threading.Event())
        seen_prog: list[tuple[int, int]] = []
        monkeypatch.setattr(ctx, "report_progress", lambda u, t, **_kw: seen_prog.append((u, t)))

        empty_bdir = tmp_path / "empty_b"
        empty_bdir.mkdir()
        assert pred_mod.score_pairs_chunked(con, empty_bdir, tmp_path / "s_emp", linker=MagicMock(), ctx=ctx) == []
        assert seen_prog == [(900, 1000)]

        # Single blocked file path, default threshold=-8.0, filtering invalid blocked_files
        bfile = tmp_path / "blocked_slice_1_part_1.parquet"
        sdir = tmp_path / "s_single"
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [1.0]}), bfile)
        seen_thresh: list[float] = []

        def _fake_score(**kw: Any) -> None:
            seen_thresh.append(float(kw["threshold_match_weight"]))
            pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [1.0]}), kw["output_path"])

        monkeypatch.setattr(splink_predict_mod, "score_blocked_pairs_chunk", _fake_score)
        out_single = pred_mod.score_pairs_chunked(con, bfile, sdir, linker=MagicMock())
        assert out_single == [sdir / "scored_slice_1_part_1.parquet"]
        assert seen_thresh == [-8.0]

        # Legacy "score" checkpoint hits cache when target is valid and non-empty
        ctx.record_checkpoint("score", "slice_1_part_1", str(out_single[0]), 1, 1)
        out_cached = pred_mod.score_pairs_chunked(
            con,
            empty_bdir,
            sdir,
            linker=MagicMock(),
            ctx=ctx,
            blocked_files=[bfile, tmp_path / "blocked_slice_1_part_99.tmp.parquet"],
        )
        assert out_cached == out_single
        assert len(seen_thresh) == 1

        # 0-byte target invalidates cache and forces rescore
        out_single[0].write_bytes(b"")
        pred_mod.score_pairs_chunked(con, empty_bdir, sdir, linker=MagicMock(), ctx=ctx, blocked_files=[bfile])
        assert len(seen_thresh) == 2


def test_resolve_predict_model_prior_pool_and_settings_edge_cases(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify _resolve_predict_model, _pool_link_type_matches, _find_prior_pool, and _build_predict_settings edge cases."""
    # Arrange
    with ProjectStore(tmp_path / "proj_mod_edge") as st:
        st.initialize_layout("ModEdge")
        with st.get_sqlite_session() as s:
            s.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=None,
                    settings_json={"comparisons": [_sn_cmp()], "__fuse_splink_version": "5.0.0"},
                )
            )
            s.commit()
        ctx = JobContext("j_me", "score_pool", {}, st, threading.Event())

        # Act & Assert: non-interned mode="POOL" vs mode="full" and mode="zmode"
        _, _, c_def, f_pool = pred_mod._resolve_predict_model(ctx, {"mode": "POOL", "threshold_match_weight": 5.0})
        _, _, c_full, f_full = pred_mod._resolve_predict_model(ctx, {"mode": "full", "threshold_match_weight": 5.0})
        _, _, _, f_zmode = pred_mod._resolve_predict_model(ctx, {"mode": "zmode", "threshold_match_weight": 5.0})
        _, _, c_none, f_none = pred_mod._resolve_predict_model(ctx, {"mode": "pool"})
        assert (c_def, f_pool) == (5.0, -8.0)
        assert (c_full, f_full, f_zmode) == (5.0, -4.0, -4.0)
        assert (c_none, f_none) == (0.0, -8.0)

    # _pool_link_type_matches & write_pool_link_type default seed=42
    p_dir = tmp_path / "pools"
    assert pred_mod._find_prior_pool(p_dir, None, p_dir / "review_pool_v3.parquet") is None
    p_dir.mkdir()
    p1 = p_dir / "review_pool_v1.parquet"
    p2 = p_dir / "review_pool_v2.parquet"
    p3 = p_dir / "review_pool_v3.parquet"
    for p in (p1, p2, p3):
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [0.0]}), p)
        pred_mod.write_pool_link_type(p, "dedupe_only")
    from fused_engine.predict.pool import read_pool_link_type

    assert read_pool_link_type(p1) == ("dedupe_only", 42)
    assert not p1.with_suffix(".link_type").exists()
    assert pred_mod._pool_link_type_matches(p1, "dedupe_only", seed=43) is False
    pq.write_table(pq.read_table(p1).replace_schema_metadata({}), p1)
    p1.with_suffix(".link_type").write_text("dedupe_only|badseed", encoding="utf-8")
    assert pred_mod._pool_link_type_matches(p1, "dedupe_only", seed=42) is False
    mv_missing_parent = ModelVersion(version="v3", parent_version="v99", kind="labels", applied=True)
    assert pred_mod._find_prior_pool(p_dir, mv_missing_parent, p3, link_type="dedupe_only", seed=42) == p2
    assert pred_mod._find_prior_pool(p_dir, None, p2, link_type="dedupe_only", seed=42) == p3

    # _build_predict_settings with mv=None, __fuse_splink_version pop, and num_tables=None
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE s_edge (unique_id BIGINT, surname VARCHAR); INSERT INTO s_edge VALUES (1, 'Smith')")
    with pytest.raises(ValueError, match="Comparisons are required"):
        pred_mod._build_predict_settings(con, None, {}, "s_edge", "dedupe_only", ["l.surname = r.surname"])
    mv_ver = ModelVersion(
        version="v1",
        kind="em",
        applied=True,
        settings_json={"comparisons": [_sn_cmp()], "__fuse_splink_version": "5.0.0", "link_type": "dedupe_only"},
    )
    s_auto = pred_mod._build_predict_settings(
        con, mv_ver, {"comparisons": [_sn_cmp()]}, "s_edge", "link_only", ["l.surname = r.surname"], num_tables=None
    )
    assert "__fuse_splink_version" not in s_auto
    assert s_auto["link_type"] == "link_only"


def test_pool_helpers_exact_tuples_and_defaults(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _part_sort_key exact tuples, _jk_expr multi_source=False, _infer_pool_multi_source error, and pool defaults."""
    # Arrange
    con = ephemeral_duckdb_con
    assert pred_mod._part_sort_key(tmp_path / "foo_part_5.parquet") == (0, 5, "foo_part_5.parquet")
    assert pred_mod._part_sort_key(tmp_path / "alpha.parquet") == (0, 0, "alpha.parquet")
    assert (
        pred_mod._jk_expr(
            ["unique_id_l", "source_dataset_l"],
            {"unique_id_l": "unique_id_l", "source_dataset_l": "source_dataset_l"},
            "l",
        )
        == '"unique_id_l" AS "join_key_l"'
    )

    bad_pq = tmp_path / "bad.parquet"
    bad_pq.write_bytes(b"corrupt")
    assert (
        pred_mod._infer_pool_multi_source(con, [bad_pq], {"source_dataset_l": "sl", "source_dataset_r": "sr"}, None)
        is False
    )

    # Empty first file + non-empty second file kills sum(...) == -1; default threshold_weight=0.0 filters [-6, 6]
    emp_pq = tmp_path / "emp.parquet"
    dat_pq = tmp_path / "dat.parquet"
    pq.write_table(
        pa.table(
            {
                "unique_id_l": pa.array([], type=pa.int64()),
                "unique_id_r": pa.array([], type=pa.int64()),
                "match_weight": pa.array([], type=pa.float64()),
            }
        ),
        emp_pq,
    )
    pq.write_table(
        pa.table({"unique_id_l": [1, 2, 3], "unique_id_r": [4, 5, 6], "match_weight": [-6.5, 0.0, 6.5]}), dat_pq
    )
    out_def = tmp_path / "out_def.parquet"
    pred_mod.generate_review_pool(con, [emp_pq, dat_pq], out_def)
    assert pq.read_table(out_def).column("unique_id_l").to_pylist() == [2]

    # pool_size=-1 produces empty pool (kills pool_size == 0 / < 0)
    out_neg = tmp_path / "out_neg.parquet"
    pred_mod.generate_review_pool(con, [dat_pq], out_neg, pool_size=-1)
    assert pq.read_table(out_neg).num_rows == 0


def test_score_pairs_chunked_mtime_and_retention_defaults(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _is_score_chunk_cached equal-mtime hit and score_pairs_chunked retention flags/overwrite/progress."""
    con = ephemeral_duckdb_con
    dat_pq = tmp_path / "dat_s.parquet"
    pq.write_table(pa.table({"unique_id_l": [1, 2], "unique_id_r": [3, 4], "match_weight": [0.0, 1.0]}), dat_pq)

    # _is_score_chunk_cached equal mtime hits cache and missing ckpt misses cache
    with ProjectStore(tmp_path / "proj_sc_mt") as st:
        st.initialize_layout("ScMtime")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_mt", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("j_mt", "score_full", {}, st, threading.Event())
        s_target = tmp_path / "scored_slice_1_part_1.parquet"
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [1.0]}), s_target)
        assert pred_mod._is_score_chunk_cached(ctx, s_target, "slice_1_part_1", dat_pq) is False

        ns = dat_pq.stat().st_mtime_ns
        os.utime(s_target, ns=(ns, ns))
        ctx.record_checkpoint("score_chunk", s_target.name, str(s_target), 1, 1)
        assert pred_mod._is_score_chunk_cached(ctx, s_target, "slice_1_part_1", dat_pq) is True

    # score_pairs_chunked passes skinny retention flags to score_blocked_pairs_chunk without mutating fake_lnk._settings_obj
    sobj = type("_S", (), {"_retain_matching_columns": True, "_retain_intermediate_calculation_columns": True})()
    fake_lnk: Any = MagicMock(_settings_obj=sobj)
    seen_kw: list[dict[str, Any]] = []

    def _spy_score(**kw: Any) -> None:
        seen_kw.append(kw)
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [1.0]}), kw["output_path"])

    monkeypatch.setattr(splink_predict_mod, "score_blocked_pairs_chunk", _spy_score)
    prog_s: list[tuple[int, int]] = []
    with ProjectStore(tmp_path / "proj_sc_prog") as st2:
        st2.initialize_layout("ScProg")
        with st2.get_sqlite_session() as s:
            s.add(Job(id="j_sp", kind="score_full", status="running"))
            s.commit()
        ctx2 = JobContext("j_sp", "score_full", {}, st2, threading.Event())
        monkeypatch.setattr(ctx2, "report_progress", lambda u, t, **_kw: prog_s.append((u, t)))
        b2 = tmp_path / "blocked_slice_2_part_1.parquet"
        pq.write_table(pa.table({"unique_id_l": [3], "unique_id_r": [4], "match_weight": [1.0]}), b2)
        pred_mod.score_pairs_chunked(
            con, tmp_path, tmp_path / "out_sp2", linker=fake_lnk, ctx=ctx2, blocked_files=[dat_pq, b2]
        )
    assert sobj._retain_matching_columns is True
    assert sobj._retain_intermediate_calculation_columns is True
    assert all(
        k["retain_matching_columns"] is False
        and k["retain_intermediate_calculation_columns"] is False
        and k["overwrite"] is True
        for k in seen_kw
    )
    assert prog_s == [(700, 1000), (900, 1000)]


def test_model_resolution_link_type_seed_and_prior_pool_ordering(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify _resolve_predict_model empty-ver detail, _pool_link_type_matches seed bounds, and _find_prior_pool ordering."""
    # Arrange
    with ProjectStore(tmp_path / "proj_m_empty") as st:
        st.initialize_layout("MEmpty")
        ctx = JobContext("j_me2", "score_pool", {}, st, threading.Event())
        with pytest.raises(FuseProblemError, match="No trained model version exists"):
            pred_mod._resolve_predict_model(ctx, {})

        with st.get_sqlite_session() as s:
            s.add(
                ModelVersion(
                    version="",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={"comparisons": [_sn_cmp()]},
                )
            )
            s.commit()
        with pytest.raises(FuseProblemError) as req_missing:
            pred_mod._resolve_predict_model(ctx, {"model_version": "2"})
        assert req_missing.value.status_code == 404
        _, mver_req, _, _ = pred_mod._resolve_predict_model(ctx, {})
        assert mver_req == "v1"

    p_dir = tmp_path / "p_ord"
    p_dir.mkdir()
    pv2 = p_dir / "review_pool_v2.parquet"
    pv10 = p_dir / "review_pool_v10.parquet"
    p_non = p_dir / "review_pool_custom.parquet"
    for p in (pv2, pv10, p_non):
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [0.0]}), p)
        pred_mod.write_pool_link_type(p, "dedupe_only", seed=10_000)

    assert pred_mod._pool_link_type_matches(pv2, "dedupe_only", seed=10_000) is True
    assert pred_mod._pool_link_type_matches(pv2, "dedupe_only", seed=50) is False
    assert pred_mod._find_prior_pool(p_dir, None, pv2, link_type="dedupe_only", seed=10_000) == pv10
    assert pred_mod._find_prior_pool(p_dir, None, pv10, link_type="dedupe_only", seed=10_000) == pv2
    pv1 = p_dir / "review_pool_v1.parquet"
    pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [0.0]}), pv1)
    pred_mod.write_pool_link_type(pv1, "dedupe_only", seed=10_000)
    assert (
        pred_mod._find_prior_pool(
            p_dir,
            ModelVersion(version="v3", parent_version="v1", kind="labels"),
            p_dir / "review_pool_v3.parquet",
            link_type="dedupe_only",
            seed=10_000,
        )
        == pv1
    )

    solo_dir = tmp_path / "p_solo"
    solo_dir.mkdir()
    psolo = solo_dir / "review_pool_v1.parquet"
    pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [0.0]}), psolo)
    pred_mod.write_pool_link_type(psolo, "dedupe_only", seed=42)
    assert pred_mod._find_prior_pool(solo_dir, None, psolo, link_type="dedupe_only", seed=42) == psolo

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE s_t3 (unique_id BIGINT, surname VARCHAR)")
    s3 = pred_mod._build_predict_settings(
        con,
        ModelVersion(version="v1", kind="em", settings_json={"comparisons": [_sn_cmp()], "link_type": "link_only"}),
        {},
        "s_t3",
        "link_only",
        ["l.surname = r.surname"],
        num_tables=3,
    )
    assert s3["link_type"] == "link_only"


_FINITE_MW_STRAT = st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False, width=64)


@given(
    weights=st.lists(st.tuples(_FINITE_MW_STRAT, _FINITE_MW_STRAT), min_size=1, max_size=40),
    tau_old=_FINITE_MW_STRAT,
    tau_new=_FINITE_MW_STRAT,
)
@example(weights=[(0.0, 0.0), (-1.5, -1.5), (2.5, 2.5)], tau_old=0.0, tau_new=0.0)
@example(weights=[(1.0, 0.999999), (-2.0, -2.0)], tau_old=1.0, tau_new=1.0)
@example(weights=[(0.0, 0.047346412799210924)], tau_old=0.0, tau_new=0.047346412799210924)
@settings(deadline=None)
def test_prop_compute_pool_flip_rate_invariants(
    weights: list[tuple[float, float]], tau_old: float, tau_new: float
) -> None:
    """Property: dual-threshold compute_pool_flip_rate satisfies [0, 1] bounds, identity, swap symmetry, and naive count."""
    n = len(weights)
    pair_ids = list(range(1, n + 1))
    uid_l = list(range(1, n + 1))
    uid_r = [i + 1000 for i in pair_ids]
    old_mw = [w[0] for w in weights]
    new_mw = [w[1] for w in weights]
    expected_flips = sum(1 for o, nw in weights if (o >= tau_old) != (nw >= tau_new))
    expected_rate = float(expected_flips) / float(n)

    with tempfile.TemporaryDirectory() as td, duckdb.connect(":memory:") as con:
        old_pq = Path(td) / "pool_old.parquet"
        new_pq = Path(td) / "pool_new.parquet"
        pq.write_table(
            pa.table(
                {
                    "pair_id": pa.array(pair_ids, type=pa.uint64()),
                    "unique_id_l": uid_l,
                    "unique_id_r": uid_r,
                    "match_weight": old_mw,
                }
            ),
            old_pq,
        )
        pq.write_table(
            pa.table(
                {
                    "pair_id": pa.array(pair_ids, type=pa.uint64()),
                    "unique_id_l": uid_l,
                    "unique_id_r": uid_r,
                    "match_weight": new_mw,
                }
            ),
            new_pq,
        )

        flips, rate = compute_pool_flip_rate(
            con, old_pq, new_pq, threshold_weight=tau_new, prev_threshold_weight=tau_old
        )
        assert 0.0 <= rate <= 1.0
        assert flips == expected_flips
        assert rate == pytest.approx(expected_rate, abs=1e-12)

        id_flips, id_rate = compute_pool_flip_rate(
            con, old_pq, old_pq, threshold_weight=tau_old, prev_threshold_weight=tau_old
        )
        assert (id_flips, id_rate) == (0, 0.0)

        swap_flips, swap_rate = compute_pool_flip_rate(
            con, new_pq, old_pq, threshold_weight=tau_old, prev_threshold_weight=tau_new
        )
        assert swap_flips == flips
        assert swap_rate == pytest.approx(rate, abs=1e-12)


def _ref_pref_key(other: Any, w: float, p: float, tb: int, ties: str) -> tuple[Any, ...]:
    if ties == "highest_weight":
        return (-w, -p, (-other if isinstance(other, int) else other))
    if ties == "random":
        return (-w, tb, other)
    return (-w, other)


def _ref_drop_tied_edges(edges: list[tuple[Any, Any, float, float, int]]) -> list[tuple[Any, Any, float, float, int]]:
    deg_w: dict[tuple[Any, float], int] = {}
    for u, v, w, _, _ in edges:
        deg_w[(u, w)] = deg_w.get((u, w), 0) + 1
        deg_w[(v, w)] = deg_w.get((v, w), 0) + 1
    return [e for e in edges if deg_w[(e[0], e[2])] == 1 and deg_w[(e[1], e[2])] == 1]


def _reference_mutual_best_peel(edges: list[tuple[Any, Any, float, float, int]], ties: str) -> dict[Any, str]:
    rem = _ref_drop_tied_edges(edges) if ties == "drop" else list(edges)
    matched: dict[Any, str] = {}
    while rem:
        best: dict[Any, tuple[tuple[Any, ...], Any]] = {}
        for u, v, w, p, tb in rem:
            for a, b in ((u, v), (v, u)):
                k = _ref_pref_key(b, w, p, tb, ties)
                if a not in best or k < best[a][0]:
                    best[a] = (k, b)
        picked = {a for a, (_, b) in best.items() if b in best and best[b][1] == a}
        if not picked:
            break
        for u, v, _, _, _ in rem:
            if u in picked and best[u][1] == v:
                matched[u] = matched[v] = str(min(u, v))
        rem = [e for e in rem if e[0] not in picked and e[1] not in picked]
    return matched


def test_f100_single_source_sbl_monotonic_chain_o1_sql_and_all_ties_parity(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-100: single-source SBL solves long monotonic chains in O(1) SQL queries with exact parity across all ties_methods."""
    from fused_engine.splink_layer import cluster as sbl_mod

    con = ephemeral_duckdb_con
    chain_len = 400
    con.execute(
        f"CREATE TABLE mc_nodes AS SELECT range::INT AS unique_id FROM range(1, {chain_len + 1}); "
        f"CREATE TABLE mc_edges AS SELECT range::INT AS unique_id_l, (range + 1)::INT AS unique_id_r, "
        f"({chain_len + 1} - range)::DOUBLE AS match_weight FROM range(1, {chain_len});"
    )
    sql_log: list[str] = []

    class _SpyCon:
        def __init__(self, raw: duckdb.DuckDBPyConnection) -> None:
            self._raw = raw

        def execute(self, sql: str, params: Any = None) -> Any:
            sql_log.append(sql)
            return self._raw.execute(sql, params) if params is not None else self._raw.execute(sql)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._raw, name)

    monkeypatch.setattr(sbl_mod, "_SBL_BMAP_FLUSH_SIZE", 64)
    spy_con: Any = _SpyCon(con)
    sbl_mod.cluster_single_best_links_standalone(spy_con, "mc_nodes", "mc_edges", "mc_out", ties_method="lowest_id")

    # O(1) SQL statements (independent of chain length 400; old peeling loop ran >200 iterations)
    assert len(sql_log) <= 20
    assert not any("_fused_sbl_rnd" in q or "__splink__df_ranked" in q for q in sql_log)
    cmap = dict(con.execute("SELECT unique_id, cluster_id FROM mc_out").fetchall())
    for i in range(1, chain_len + 1, 2):
        assert cmap[i] == str(i)
        assert cmap[i + 1] == str(i)

    # Exact parity against reference mutual-best peeling across all 4 ties_methods on a complex int graph
    raw_edges = [
        (1, 2, 10.0, 0.99),
        (2, 3, 8.0, 0.95),
        (3, 4, 8.0, 0.95),
        (4, 5, 6.0, 0.90),
        (5, 6, 6.0, 0.92),
        (5, 10, 6.0, 0.92),
        (7, 8, 5.0, 0.85),
        (7, 9, 5.0, 0.85),
        (8, 9, 5.0, 0.85),
        (11, 12, 4.0, 0.80),
    ]
    con.execute("CREATE TABLE par_nodes AS SELECT range::INT AS unique_id FROM range(1, 14)")
    con.execute(
        "CREATE TABLE par_edges (unique_id_l INT, unique_id_r INT, match_weight DOUBLE, match_probability DOUBLE)"
    )
    con.executemany("INSERT INTO par_edges VALUES (?, ?, ?, ?)", raw_edges)
    hashed = {
        (int(u), int(v)): int(tb)
        for u, v, tb in con.execute(
            "SELECT LEAST(unique_id_l, unique_id_r), GREATEST(unique_id_l, unique_id_r), hash(LEAST(unique_id_l, unique_id_r), GREATEST(unique_id_l, unique_id_r), 77) FROM par_edges"
        ).fetchall()
    }
    ref_in = [(min(u, v), max(u, v), w, p, hashed[(min(u, v), max(u, v))]) for u, v, w, p in raw_edges]

    monkeypatch.setattr(sbl_mod, "_SBL_BMAP_FLUSH_SIZE", 2)
    for ties in ("lowest_id", "highest_weight", "drop", "random"):
        out_tbl = f"par_out_{ties}"
        sbl_mod.cluster_single_best_links_standalone(con, "par_nodes", "par_edges", out_tbl, ties_method=ties, seed=77)
        got = {int(u): str(c) for u, c in con.execute(f"SELECT unique_id, cluster_id FROM {out_tbl}").fetchall()}
        ref_matched = _reference_mutual_best_peel(ref_in, ties)
        expected = {i: ref_matched.get(i, str(i)) for i in range(1, 14)}
        assert got == expected, f"Parity mismatch for ties_method={ties!r}"


def test_f119_sbl_single_source_colon_ids_not_misclassified_as_multisource(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify F-119: cluster_single_best_links_standalone(is_multisource=False) preserves same-prefix colon UIDs as single-source matches."""
    from fused_engine.splink_layer import cluster as sbl_mod

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE c_nodes (unique_id VARCHAR); "
        "INSERT INTO c_nodes VALUES ('org:1'), ('org:2'), ('dept:1'), ('dept:2'), ('dept:3'); "
        "CREATE TABLE c_edges (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO c_edges VALUES ('org:1', 'org:2', 9.0), ('dept:1', 'dept:2', 8.0), ('org:1', 'dept:3', 4.0); "
        "CREATE TABLE c_hs_nodes (source_dataset VARCHAR, unique_id VARCHAR); "
        "INSERT INTO c_hs_nodes VALUES ('s1', 'org:1'), ('s1', 'org:2'), ('s2', 'dept:1'), ('s2', 'dept:2'); "
        "CREATE TABLE c_hs_edges (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO c_hs_edges VALUES ('s1', 'org:1', 's1', 'org:2', 9.0), ('s2', 'dept:1', 's2', 'dept:2', 8.0);"
    )

    # Single-source dedupe_only (is_multisource=False): same-prefix matches ('org:1' <-> 'org:2', 'dept:1' <-> 'dept:2') MUST survive
    sbl_mod.cluster_single_best_links_standalone(con, "c_nodes", "c_edges", "c_out_dedupe", is_multisource=False)
    m_ded = dict(con.execute("SELECT unique_id, cluster_id FROM c_out_dedupe").fetchall())
    assert m_ded["org:1"] == m_ded["org:2"]
    assert m_ded["dept:1"] == m_ded["dept:2"]
    assert m_ded["dept:3"] != m_ded["org:1"]

    # Even with source_dataset columns present, explicit is_multisource=False forces single-source dedupe
    sbl_mod.cluster_single_best_links_standalone(con, "c_hs_nodes", "c_hs_edges", "c_out_hs_ded", is_multisource=False)
    m_hs_ded = dict(con.execute("SELECT unique_id, cluster_id FROM c_out_hs_ded").fetchall())
    assert m_hs_ded["org:1"] == m_hs_ded["org:2"]
    assert m_hs_ded["dept:1"] == m_hs_ded["dept:2"]

    # Explicit is_multisource=True treats colon prefixes as sources and drops intra-source edges
    sbl_mod.cluster_single_best_links_standalone(con, "c_nodes", "c_edges", "c_out_ms", is_multisource=True)
    m_ms = dict(con.execute("SELECT unique_id, cluster_id FROM c_out_ms").fetchall())
    assert m_ms["org:1"] == m_ms["dept:3"]
    assert m_ms["org:1"] != m_ms["org:2"]
    assert m_ms["dept:1"] != m_ms["dept:2"]


def test_f001_resolve_predict_model_rejects_nonexistent_and_blank_explicit_version(tmp_path: Path) -> None:
    """Verify F-001: _resolve_predict_model fails cleanly on nonexistent or blank explicit model_version instead of falling back to active model."""
    with ProjectStore(tmp_path / "proj_f001_pred") as st:
        st.initialize_layout("F001Pred")
        with st.get_sqlite_session() as s:
            s.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=1.5,
                    settings_json={"comparisons": [_sn_cmp()]},
                )
            )
            s.commit()
        ctx = JobContext("j_f001", "score_full", {}, st, threading.Event())

        with pytest.raises(FuseProblemError) as exc_missing:
            pred_mod._resolve_predict_model(ctx, {"model_version": "v999", "mode": "full"})
        assert (exc_missing.value.status_code, exc_missing.value.code) == (404, "MODEL_NOT_FOUND")
        assert "no active model exists" not in exc_missing.value.detail

        for blank_ver in ("", "   "):
            with pytest.raises(FuseProblemError) as exc_blank:
                pred_mod._resolve_predict_model(ctx, {"model_version": blank_ver, "mode": "full"})
            assert (exc_blank.value.status_code, exc_blank.value.code) == (400, "INVALID_MODEL_VERSION")


def test_pr43_67_127_pool_flip_rate_symmetric_and_prior_only_nonfinite_tmw(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """PR43-67 & PR43-127: compute_pool_flip_rate uses FULL OUTER JOIN symmetry; prior-only scoring handles inf/-inf/nan without BinderException."""
    from fused_engine.splink_layer.predict import score_blocked_pairs_chunk

    con = ephemeral_duckdb_con
    p_prev, p_curr = tmp_path / "p_prev.parquet", tmp_path / "p_curr.parquet"
    pq.write_table(pa.table({"pair_id": pa.array([1, 2], type=pa.uint64()), "match_weight": [1.0, -1.0]}), p_prev)
    pq.write_table(
        pa.table({"pair_id": pa.array([1, 2, 3], type=pa.uint64()), "match_weight": [1.0, -1.0, 2.0]}), p_curr
    )
    flips_fwd, rate_fwd = compute_pool_flip_rate(con, p_prev, p_curr, threshold_weight=0.0)
    flips_rev, rate_rev = compute_pool_flip_rate(con, p_curr, p_prev, threshold_weight=0.0)
    assert flips_fwd == 1
    assert rate_fwd == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert flips_rev == flips_fwd
    assert rate_rev == pytest.approx(rate_fwd, abs=1e-12)

    # PR43-127: prior-only chunk & pool scoring handle -inf / +inf / nan cleanly
    con.execute("CREATE TABLE pr43_127 (unique_id INT, fn VARCHAR); INSERT INTO pr43_127 VALUES (1, 'A'), (2, 'A');")
    lnk = create_splink_linker(
        con,
        "pr43_127",
        {"link_type": "dedupe_only", "probability_two_random_records_match": 0.5, "comparisons": []},
        validate_settings=False,
    )
    blk = tmp_path / "blk127.parquet"
    pq.write_table(pa.table({"join_key_l": [1], "join_key_r": [2], "match_key": ["0"]}), blk)
    out_ninf = score_blocked_pairs_chunk(lnk, blk, tmp_path / "sc_ninf.parquet", threshold_match_weight=float("-inf"))
    out_pinf = score_blocked_pairs_chunk(lnk, blk, tmp_path / "sc_pinf.parquet", threshold_match_weight=float("inf"))
    assert pq.read_metadata(out_ninf).num_rows == 1
    assert pq.read_metadata(out_pinf).num_rows == 0
    with pytest.raises(ValueError, match="NaN"):
        score_blocked_pairs_chunk(lnk, blk, tmp_path / "sc_nan.parquet", threshold_match_weight=float("nan"))

    pool_ninf = score_pool_pairs(lnk, blk, tmp_path / "pl_ninf.parquet", threshold_match_weight=float("-inf"))
    pool_pinf = score_pool_pairs(lnk, blk, tmp_path / "pl_pinf.parquet", threshold_match_weight=float("inf"))
    assert pq.read_metadata(pool_ninf).num_rows == 1
    assert pq.read_metadata(pool_pinf).num_rows == 0
    with pytest.raises(ValueError, match="NaN"):
        score_pool_pairs(lnk, blk, tmp_path / "pl_nan.parquet", threshold_match_weight=float("nan"))


def test_pr43_106_generate_review_pool_custom_source_dataset_column(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """PR43-106: generate_review_pool resolves custom source_dataset_column_name avoiding pair_id collisions and false flips."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE cust_a (unique_id INT, origin VARCHAR, surname VARCHAR); "
        "INSERT INTO cust_a VALUES (1, 'cust_a', 'Smith'), (2, 'cust_a', 'Smith');"
    )
    con.execute(
        "CREATE TABLE cust_b (unique_id INT, origin VARCHAR, surname VARCHAR); "
        "INSERT INTO cust_b VALUES (1, 'cust_b', 'Smith'), (2, 'cust_b', 'Smith');"
    )
    rows_l, rows_r, src_l, src_r, mws = [], [], [], [], []
    # 4 cross-source pairs + 2 intra-source pairs across cust_a and cust_b using custom 'origin_l'/'origin_r'
    pairs = [
        ("cust_a", 1, "cust_b", 1),
        ("cust_a", 1, "cust_b", 2),
        ("cust_a", 2, "cust_b", 1),
        ("cust_a", 2, "cust_b", 2),
        ("cust_a", 1, "cust_a", 2),
        ("cust_b", 1, "cust_b", 2),
    ]
    for sl, ul, sr, ur in pairs:
        src_l.append(sl)
        rows_l.append(ul)
        src_r.append(sr)
        rows_r.append(ur)
        mws.append(1.0)
    sc_pq, pool_v1, pool_v2 = (
        tmp_path / "sc106.parquet",
        tmp_path / "pool106_v1.parquet",
        tmp_path / "pool106_v2.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "origin_l": src_l,
                "unique_id_l": rows_l,
                "origin_r": src_r,
                "unique_id_r": rows_r,
                "match_weight": mws,
                "match_key": ["0"] * len(pairs),
            }
        ),
        sc_pq,
    )
    pred_mod.generate_review_pool(con, sc_pq, pool_v1, threshold_weight=0.0, pool_size=20, seed=42)
    t_v1 = pq.read_table(pool_v1)
    assert len(set(t_v1.column("pair_id").to_pylist())) == len(pairs)
    assert all("-__-" in str(jk) for jk in t_v1.column("join_key_l").to_pylist())
    assert "source_dataset_l" in t_v1.schema.names

    lnk = create_splink_linker(
        con,
        {"cust_a": "cust_a", "cust_b": "cust_b"},
        {
            "link_type": "link_and_dedupe",
            "source_dataset_column_name": "origin",
            "probability_two_random_records_match": 0.5,
            "comparisons": [_sn_cmp()],
            "blocking_rules_to_generate_predictions": ["l.surname = r.surname"],
        },
        tmp_path / "lnk106",
        validate_settings=False,
    )
    score_pool_pairs(lnk, pool_v1, pool_v2, threshold_match_weight=None)
    assert compute_pool_flip_rate(con, pool_v1, pool_v2, threshold_weight=0.0) == (0, 0.0)


def test_f029_pool_mode_bypasses_fast_path_when_floor_lowered(tmp_path: Path) -> None:
    """F-029: Default mode='pool' must bypass fast-path when requested floor is below prior scored_floor."""
    with ProjectStore(tmp_path / "proj_f029") as st:
        st.initialize_layout("F029PoolFloor")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); "
            "INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": 0.5,
            "blocking_rules_to_generate_predictions": rl,
            "comparisons": [cmp],
        }
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_hi", kind="score_pool", status="running"),
                    Job(id="j_v2_hi", kind="score_pool", status="running"),
                    Job(id="j_v3_lo", kind="score_pool", status="running"),
                    Job(id="j_lo", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json=mvc),
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=False,
                        threshold_weight=0.0,
                        settings_json=mvc,
                    ),
                    ModelVersion(
                        version="v3",
                        parent_version="v2",
                        kind="labels",
                        applied=False,
                        threshold_weight=0.0,
                        settings_json=mvc,
                    ),
                ]
            )
            s.commit()

        # First run at an artificially high floor traps v1 scored_pairs and review_pool_v1 empty
        pred_mod.run_predict_job(
            JobContext(
                "j_hi",
                "score_pool",
                {"mode": "pool", "model_version": "v1", "num_chunks": 1, "score_floor": 100.0},
                st,
                threading.Event(),
            )
        )
        bhash = pred_mod.compute_blocking_hash(con, {"norm_c": "norm_c"}, rl)
        pdir = st.project_dir / "pairs" / bhash / "pool"
        sdir_v1 = st.project_dir / "pairs" / bhash / "scored" / "v1"
        assert pq.read_metadata(pdir / "review_pool_v1.parquet").num_rows == 0
        assert pred_mod.read_scored_floor(sdir_v1) == pytest.approx(100.0)

        # Child v2 at same high floor (100.0) takes fast-path without creating scored/v2/
        pred_mod.run_predict_job(
            JobContext(
                "j_v2_hi",
                "score_pool",
                {"mode": "pool", "model_version": "v2", "num_chunks": 1, "score_floor": 100.0},
                st,
                threading.Event(),
            )
        )
        assert pq.read_metadata(pdir / "review_pool_v2.parquet").num_rows == 0
        assert not (st.project_dir / "pairs" / bhash / "scored" / "v2").exists()

        # Grandchild v3 in default mode='pool' with lowered floor (-8.0) must bypass chained empty v2 pool
        pred_mod.run_predict_job(
            JobContext("j_v3_lo", "score_pool", {"model_version": "v3", "num_chunks": 1}, st, threading.Event())
        )
        assert pq.read_metadata(pdir / "review_pool_v3.parquet").num_rows == 1
        assert pred_mod.read_scored_floor(st.project_dir / "pairs" / bhash / "scored" / "v3") == pytest.approx(-8.0)

        # Same model v1 re-run in default mode='pool' with lowered threshold/floor must rebuild scored_pairs & pool
        pred_mod.run_predict_job(
            JobContext("j_lo", "score_pool", {"model_version": "v1", "num_chunks": 1}, st, threading.Event())
        )
        assert pq.read_metadata(pdir / "review_pool_v1.parquet").num_rows == 1
        assert pred_mod.read_scored_floor(sdir_v1) == pytest.approx(-8.0)
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (1,)


def test_score_chunk_cached_size_progress_and_timing(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _is_score_chunk_cached 0/1-byte size bounds, cached chunk progress=900, and duration_ms timing."""
    import time

    from sqlalchemy import select

    from fused_engine import sqlutil as su
    from fused_engine.storage.models import JobCheckpoint

    con = ephemeral_duckdb_con
    b1 = tmp_path / "blocked_slice_1_part_1.parquet"
    b2 = tmp_path / "blocked_slice_2_part_1.parquet"
    tbl = pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [1.0]})
    pq.write_table(tbl, b1)
    pq.write_table(tbl, b2)

    with ProjectStore(tmp_path / "proj_sc_timing") as st:
        st.initialize_layout("ScTiming")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_sct", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("j_sct", "score_full", {}, st, threading.Event())
        sdir = tmp_path / "s_timing"
        sdir.mkdir()
        s1 = sdir / "scored_slice_1_part_1.parquet"
        s2 = sdir / "scored_slice_2_part_1.parquet"

        fake_ctx: Any = type(
            "_FakeCtx", (), {"check_cancelled": lambda _s: None, "is_checkpoint_done": lambda _s, *_a: True}
        )()
        ns = max(b1.stat().st_mtime_ns, b2.stat().st_mtime_ns) + 10_000_000
        with monkeypatch.context() as mp:
            mp.setattr(su, "is_valid_parquet", lambda _p: True)
            s1.write_bytes(b"")
            os.utime(s1, ns=(ns, ns))
            assert pred_mod._is_score_chunk_cached(fake_ctx, s1, "slice_1_part_1", b1) is False
            s1.write_bytes(b"x")
            os.utime(s1, ns=(ns, ns))
            assert pred_mod._is_score_chunk_cached(fake_ctx, s1, "slice_1_part_1", b1) is True

        pq.write_table(tbl, s1)
        pq.write_table(tbl, s2)
        os.utime(s1, ns=(ns, ns))
        os.utime(s2, ns=(ns, ns))
        ctx.record_checkpoint("score_chunk", s1.name, str(s1), 1, 1)
        ctx.record_checkpoint("score_chunk", s2.name, str(s2), 1, 1)
        prog: list[tuple[int, int]] = []
        monkeypatch.setattr(ctx, "report_progress", lambda u, t, **_kw: prog.append((u, t)))
        pred_mod.score_pairs_chunked(con, tmp_path, sdir, linker=MagicMock(), ctx=ctx, blocked_files=[b1, b2])
        assert prog == [(700, 1000), (900, 1000)]

        s3_dir = tmp_path / "s_timing_uncached"
        with monkeypatch.context() as mp:
            mp.setattr(
                splink_predict_mod,
                "score_blocked_pairs_chunk",
                lambda *_a, **kw: pq.write_table(tbl, kw["output_path"]),
            )
            mp.setattr(time, "perf_counter", iter([10.0, 11.5]).__next__)
            pred_mod.score_pairs_chunked(con, tmp_path, s3_dir, linker=MagicMock(), ctx=ctx, blocked_files=[b1])
        with st.get_sqlite_session() as s:
            ck = s.scalar(
                select(JobCheckpoint).where(
                    JobCheckpoint.job_id == "j_sct",
                    JobCheckpoint.step == "score_chunk",
                    JobCheckpoint.chunk_key == "scored_slice_1_part_1.parquet",
                )
            )
            assert ck is not None
            assert ck.duration_ms == 1500


def test_pool_src_cols_resolution_edge_cases() -> None:
    """Verify _resolve_pool_src_cols handles source_dataset, uid exclusion, non-_l continue, skinny vs wide, and pair counts."""
    import fused_engine.predict.pool as pool_mod

    def _cmap(cols: list[str]) -> dict[str, str]:
        return {c.lower(): c for c in cols}

    c_sd = ["source_dataset_l", "source_dataset_r"]
    assert pool_mod._resolve_pool_src_cols(c_sd, _cmap(c_sd), "unique_id_l", "unique_id_r") == (
        "source_dataset_l",
        "source_dataset_r",
    )
    c_pid = ["person_id_l", "person_id_r", "match_key"]
    assert pool_mod._resolve_pool_src_cols(c_pid, _cmap(c_pid), "person_id_l", "person_id_r") == (None, None)

    c_cont = ["match_key", "tf_a_l", "unique_id_l", "unique_id_r", "origin_l", "origin_r"]
    assert pool_mod._resolve_pool_src_cols(c_cont, _cmap(c_cont), "unique_id_l", "unique_id_r") == (
        "origin_l",
        "origin_r",
    )

    c_nomk = ["unique_id_l", "unique_id_r", "custom_val_l", "custom_val_r"]
    assert pool_mod._resolve_pool_src_cols(c_nomk, _cmap(c_nomk), "unique_id_l", "unique_id_r") == (None, None)

    c_wide = ["match_key", "gamma_fn", "unique_id_l", "unique_id_r", "fn_l", "fn_r"]
    assert pool_mod._resolve_pool_src_cols(c_wide, _cmap(c_wide), "unique_id_l", "unique_id_r") == (None, None)

    c_one = ["match_key", "unique_id_l", "unique_id_r", "batch_l", "batch_r"]
    assert pool_mod._resolve_pool_src_cols(c_one, _cmap(c_one), "unique_id_l", "unique_id_r") == ("batch_l", "batch_r")

    c_two = ["match_key", "unique_id_l", "unique_id_r", "batch_l", "batch_r", "tag_l", "tag_r"]
    assert pool_mod._resolve_pool_src_cols(c_two, _cmap(c_two), "unique_id_l", "unique_id_r") == (None, None)


def test_pool_defaults_empty_schema_single_src_and_finalize(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pool defaults (200k/42), pool_size=0 empty schema, single-side src, meta parsing, and 1e9 boundary."""
    import fused_engine.predict.pool as pool_mod
    from fused_engine import sqlutil as su

    con = ephemeral_duckdb_con
    jk_in = tmp_path / "jk_only.parquet"
    pq.write_table(pa.table({"join_key_l": [1], "join_key_r": [2], "match_weight": [0.5]}), jk_in)

    assert pool_mod._infer_pool_multi_source(con, [jk_in], {}, None, src_l="sl", src_r="sr") is False

    seen_sql: list[str] = []
    orig_copy = su.copy_parquet_atomic

    def _spy_copy(c: Any, q: str, p: Path) -> None:
        seen_sql.append(q)
        orig_copy(c, q, p)

    with monkeypatch.context() as mp:
        mp.setattr(su, "copy_parquet_atomic", _spy_copy)
        pred_mod.generate_review_pool(con, jk_in, tmp_path / "pool_def.parquet")
    assert "reservoir(200000 ROWS) REPEATABLE (42)" in seen_sql[0]

    p0_out = tmp_path / "pool_sz0.parquet"
    pred_mod.generate_review_pool(con, jk_in, p0_out, pool_size=0)
    assert "unique_id_l" not in pq.read_schema(p0_out).names

    one_src = tmp_path / "one_src_only_r.parquet"
    one_out = tmp_path / "one_src_out.parquet"
    pq.write_table(
        pa.table({"source_dataset_r": ["b"], "unique_id_l": [1], "unique_id_r": [2], "match_weight": [0.0]}), one_src
    )
    pred_mod.generate_review_pool(con, one_src, one_out, threshold_weight=0.0, pool_size=5)
    assert "source_dataset_l" not in pq.read_schema(one_out).names

    assert pool_mod._parse_pool_meta_value(" |42") is None
    pool_mod.write_pool_link_type(tmp_path / "nonexistent_pool.parquet", "dedupe_only")
    pq_lt = tmp_path / "review_pool_v1.parquet"
    pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [0.0]}), pq_lt)
    pool_mod.write_pool_link_type(pq_lt, "dedupe_only", seed=42)
    assert pool_mod._pool_link_type_matches(pq_lt, "dedupe_only", seed=42) is True
    assert pool_mod._find_prior_pool(tmp_path, None, pq_lt, link_type="dedupe_only", seed=42) == pq_lt

    # _finalize_review_pool cfg fallback for preferred_src and exact boundary_width=1e9 fallback
    with ProjectStore(tmp_path / "proj_fin") as st:
        st.initialize_layout("FinPool")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_fin", kind="score_pool", status="running"))
            s.commit()
        ctx = JobContext("j_fin", "score_pool", {}, st, threading.Event())
        seen_pref_src: list[str | None] = []
        orig_gen = pool_mod.generate_review_pool

        def _spy_gen(*a: Any, **kw: Any) -> Path:
            seen_pref_src.append(kw.get("preferred_src"))
            return orig_gen(*a, **kw)

        sf_1e9 = tmp_path / "scored_1e9.parquet"
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [1e9]}), sf_1e9)
        p_fin = tmp_path / "fin_pool.parquet"
        with monkeypatch.context() as mp:
            mp.setattr(pred_mod, "generate_review_pool", _spy_gen)
            pool_mod._finalize_review_pool(
                con,
                ctx,
                {"source_dataset_column_name": "origin", "seed": 42},
                {},
                [sf_1e9],
                p_fin,
                0.0,
                10,
                "dedupe_only",
                {},
                "pool",
            )
        assert seen_pref_src == ["origin", "origin"]
        assert pq.read_metadata(p_fin).num_rows == 1
