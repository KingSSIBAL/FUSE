"""Unit tests for RESERVOIR review pool, pair_id flip join, 70/20/10 CTE queue sampler, and candidate materialization."""

from __future__ import annotations

import sqlite3
import threading
import traceback
from typing import TYPE_CHECKING, Any, cast

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

import fused_engine.training as tr_mod
from fused_engine.api.routers.dashboard import load_sqlite_label_rows
from fused_engine.api.routers.review import dedup_and_format_batch
from fused_engine.jobs.context import JobContext
from fused_engine.predict import generate_review_pool
from fused_engine.review import (
    _source_meta,
    apportion_batch_quotas,
    materialize_round_candidates,
    sample_review_batch_cte,
)
from fused_engine.splink_layer import training as splink_training
from fused_engine.splink_layer.predict import compute_pool_flip_rate, create_splink_linker, score_pool_pairs
from fused_engine.storage.models import Job, Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from httpx import AsyncClient


@pytest.fixture
def t_store(tmp_path: Path) -> Generator[ProjectStore, None, None]:
    st = ProjectStore(tmp_path / "tproj")
    st.initialize_layout("Training Project")
    try:
        yield st
    finally:
        st.close()


def _exact(col: str) -> dict[str, Any]:
    return cast("dict[str, Any]", cast("Any", cl.ExactMatch(col).get_comparison("duckdb")).as_dict())


def _run_job(
    st: ProjectStore, jid: str, kind: str, p: dict[str, Any], fn: Callable[[JobContext], None] = tr_mod.run_training_job
) -> JobContext:
    with st.get_sqlite_session() as s:
        s.add(Job(id=jid, kind=kind, status="running", params_json=p))
        s.commit()
    ctx = JobContext(job_id=jid, kind=kind, params=p, store=st, cancel_flag=threading.Event())
    fn(ctx)
    return ctx


def _lbl(lid: str, ls: str, ul: str, ur: str, sc: float, src: str = "rp") -> Label:
    return Label(
        id=lid,
        label_set_id=ls,
        uid_l=ul,
        uid_r=ur,
        clerical_match_score=sc,
        src_l=src,
        src_r=src,
        reviewer="e",
        queue_source="al",
    )


def test_reservoir_pool_pair_id_flip_join_cte_sampler_and_candidates(tmp_path: Path) -> None:
    """Verify P-16 RESERVOIR pool + pair_id flip join, P-17 70/20/10 CTE sampler, and P-05 candidate materialization."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE ds_a (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO ds_a VALUES (1,'Alice','S'),(2,'Bob','J'),(3,'Cara','K'); "
            "CREATE TABLE ds_b (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO ds_b VALUES (1,'Alicia','S'),(2,'Rob','J'),(3,'Carl','K');"
        )
        scored_in = tmp_path / "scored_in.parquet"
        pool_raw = tmp_path / "pool_raw.parquet"
        pool_v1 = tmp_path / "pool_v1.parquet"
        pool_v2 = tmp_path / "pool_v2.parquet"
        con.execute(
            f"COPY (SELECT '0' AS match_key, 'ds_a' AS source_dataset_l, 1 AS unique_id_l, 'ds_b' AS source_dataset_r, 1 AS unique_id_r, 1.5 AS match_weight, 0.74 AS match_probability "
            f"UNION ALL SELECT '0','ds_a',2,'ds_b',2,-1.5,0.26 UNION ALL SELECT '0','ds_a',3,'ds_b',3,9.0,0.998) TO '{scored_in.as_posix()}'"
        )
        generate_review_pool(
            con, scored_in, pool_raw, threshold_weight=0.0, boundary_width=6.0, pool_size=200_000, seed=42
        )
        assert con.execute(f"SELECT COUNT(*) FROM read_parquet('{pool_raw.as_posix()}')").fetchone() == (2,)

        cfg_v1 = {
            "link_type": "link_only",
            "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
            "comparisons": [_exact("fn")],
        }
        lnk1 = create_splink_linker(
            con, {"ds_a": "ds_a", "ds_b": "ds_b"}, cfg_v1, tmp_path / "l1", validate_settings=False
        )
        score_pool_pairs(lnk1, pool_raw, pool_v1, threshold_match_weight=None)
        cols_v1 = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pool_v1.as_posix()}')").fetchall()}
        assert "pair_id" in cols_v1

        v1_tbl = pq.read_table(pool_v1)
        flipped_weights = [-float(w) for w in v1_tbl.column("match_weight").to_pylist()]
        idx_mw = v1_tbl.schema.get_field_index("match_weight")
        pq.write_table(v1_tbl.set_column(idx_mw, "match_weight", pa.array(flipped_weights, type=pa.float64())), pool_v2)
        flips, rate = compute_pool_flip_rate(con, pool_v1, pool_v2, threshold_weight=0.0)
        assert flips == 2
        assert rate == pytest.approx(1.0)

        con.execute(
            "CREATE TABLE pool_cte (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO pool_cte VALUES ('1','a','1','a',5.0,0.97),('1','a','2','b',0.05,0.51),('3','a','4','b',0.1,0.52),"
            "('5','a','6','b',-3.5,0.08),('7','a','8','b',3.5,0.92),('9','a','10','b',2.0,0.80);"
        )
        batch = sample_review_batch_cte(
            con, "pool_cte", batch_size=10, threshold_weight=0.0, suspicious_uids=["a:9"], seed=42
        )
        assert len(batch) > 0
        assert all(
            not (
                r["unique_id"] == r.get("best_candidate_id") and r.get("source_dataset") == r.get("best_candidate_src")
            )
            for r in batch
        )
        assert bool({"uncertain", "suspicious"} & {r["stratum"] for r in batch})

        rows = [("1", "a", "9", "b", 3.0), ("1", "a", "2", "b", 3.0), ("1", "a", "5", "a", 3.0)]
        con.execute(
            "CREATE TABLE tied_p (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE)"
        )
        con.executemany("INSERT INTO tied_p VALUES (?, ?, ?, ?, ?)", rows)
        cand_pq = tmp_path / "round_1_candidates.parquet"
        materialize_round_candidates(con, "tied_p", ["a:1"], cand_pq, top_k=2)
        assert con.execute(
            "SELECT source_dataset_r, unique_id_r FROM read_parquet(?)", [cand_pq.as_posix()]
        ).fetchall() == [("a", "5"), ("b", "2")]
    finally:
        con.close()


def test_review_source_meta_escaped_identifiers() -> None:
    """Verify _source_meta in review.py safely escapes table names with special characters."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE \"review-pool.scored\" (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); INSERT INTO \"review-pool.scored\" VALUES ('1', '2', 3.0, 0.88);"
        )
        src_sql, _, uid_l, uid_r, _, _, _, _ = _source_meta(con, "review-pool.scored")
        assert "review-pool.scored" in src_sql
        assert uid_l == "unique_id_l"
        assert uid_r == "unique_id_r"
        cnt = con.execute(f"SELECT COUNT(*) FROM {src_sql}").fetchone()
        assert cnt == (1,)
    finally:
        con.close()


def test_materialize_round_candidates_none_min_weight(tmp_path: Path) -> None:
    """Verify materialize_round_candidates guards against min_weight is None and honors dynamic min(-4.0, threshold_w - 6.0)."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE scored_cand (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_cand VALUES ('1', 'a', '2', 'b', 2.5), ('1', 'a', '3', 'b', -1.0), ('1', 'a', '4', 'b', -7.5), ('1', 'a', '5', 'b', -9.5);"
        )
        out_pq = tmp_path / "candidates_none_mw.parquet"
        res = materialize_round_candidates(con, "scored_cand", ["a:1"], out_pq, min_weight=None)
        assert res.is_file()
        rows = con.execute(
            f"SELECT unique_id_r FROM read_parquet('{res.as_posix()}') ORDER BY match_weight DESC"
        ).fetchall()
        assert rows == [("2",), ("3",)]

        dyn_pq = tmp_path / "candidates_dyn_mw.parquet"
        threshold_w = -2.5
        materialize_round_candidates(con, "scored_cand", ["a:1"], dyn_pq, min_weight=min(-4.0, threshold_w - 6.0))
        dyn_rows = con.execute(
            f"SELECT unique_id_r FROM read_parquet('{dyn_pq.as_posix()}') ORDER BY match_weight DESC"
        ).fetchall()
        assert dyn_rows == [("2",), ("3",), ("4",)]

        inf_pq = tmp_path / "candidates_inf_mw.parquet"
        materialize_round_candidates(con, "scored_cand", ["a:1"], inf_pq, min_weight=float("-inf"))
        inf_rows = con.execute(
            f"SELECT unique_id_r FROM read_parquet('{inf_pq.as_posix()}') ORDER BY match_weight DESC"
        ).fetchall()
        assert inf_rows == [("2",), ("3",), ("4",), ("5",)]
    finally:
        con.close()


def test_review_colon_uid_escaped_cols_and_large_seen_uids(tmp_path: Path) -> None:
    """Verify colon-containing UIDs on default single-source, escaped column names, and PyArrow temp-table seen_uids."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            'CREATE TABLE colon_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE, "col""q" VARCHAR); '
            "INSERT INTO colon_pool VALUES ('urn:100', 'urn:200', 0.2, 0.55, 'x'), ('urn:100', 'urn:300', 2.0, 0.80, 'y'), ('urn:400', 'urn:500', 0.3, 0.57, 'z');"
        )
        big_seen = [f"urn:{i}" for i in range(100, 350)] + [f"urn:{i}" for i in range(1000, 2000)]
        batch = sample_review_batch_cte(
            con, "colon_pool", batch_size=10, threshold_weight=0.0, seen_uids=big_seen, seed=42
        )
        uids = {r["unique_id"] for r in batch}
        assert "urn:100" not in uids
        assert "urn:200" not in uids
        assert bool({"urn:400", "urn:500"} & uids)

        cand_pq = tmp_path / "colon_cands.parquet"
        materialize_round_candidates(con, "colon_pool", ["urn:100"], cand_pq, min_weight=-4.0, top_k=10)
        rows = con.execute(
            'SELECT anchor_uid, unique_id_r, "col""q" FROM read_parquet(?) ORDER BY match_weight DESC',
            [cand_pq.as_posix()],
        ).fetchall()
        assert rows == [("urn:100", "urn:300", "y"), ("urn:100", "urn:200", "x")]
    finally:
        con.close()


def test_non_unique_id_training_retrain_and_review_id_l_r(t_store: ProjectStore, tmp_path: Path) -> None:
    """Verify run_training_job, run_retrain_round_job fallback, _register_labels_table, and review helpers on id-keyed inputs."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE items (id INT, fn VARCHAR, sn VARCHAR); INSERT INTO items VALUES (1,'Alice','Smith'),(2,'Alice','Smith'),(3,'Bob','Jones'),(4,'Bob','Jones')"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "items"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )

    _run_job(t_store, "j_id_tr", "train_em", {"kind": "em"})
    with t_store.get_sqlite_session() as s:
        mv1 = s.get(ModelVersion, "v1")
        assert mv1 is not None
        assert mv1.settings_json["unique_id_column_name"] == "id"
        s.delete(mv1)
        s.add(LabelSet(id="ls_id", name="IdLS", kind="human"))
        s.flush()
        s.add_all([_lbl("li1", "ls_id", "1", "2", 1.0, "items"), _lbl("li2", "ls_id", "1", "3", 0.0, "items")])
        s.commit()

    lbl_tbl = tr_mod._register_labels_table(
        con,
        {"items": "items"},
        t_store.read_config(),
        None,
        "ls_id",
        [
            {
                "unique_id_l": "1",
                "source_dataset_l": "items",
                "unique_id_r": "2",
                "source_dataset_r": "items",
                "clerical_match_score": 1.0,
            }
        ],
    )
    try:
        cols = {str(r[0]) for r in con.execute(f'DESCRIBE "{lbl_tbl}"').fetchall()}
        assert {"id_l", "id_r"} <= cols
    finally:
        con.execute(f'DROP TABLE IF EXISTS "{lbl_tbl}"')

    _run_job(
        t_store,
        "j_id_rt",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_id"},
        tr_mod.run_retrain_round_job,
    )
    with t_store.get_sqlite_session() as s:
        mv_rt = s.get(ModelVersion, "v1")
        assert mv_rt is not None
        assert mv_rt.settings_json["unique_id_column_name"] == "id"

    con.execute(
        "CREATE TABLE pool_id (id_l INT, id_r INT, join_key_l VARCHAR, join_key_r VARCHAR, match_weight DOUBLE); INSERT INTO pool_id VALUES (10, 20, 'jk10', 'jk20', 0.2), (10, 30, 'jk10', 'jk30', 2.5)"
    )
    _, _, u_l, u_r, *_ = _source_meta(con, "pool_id")
    assert u_l == "id_l"
    assert u_r == "id_r"
    batch = sample_review_batch_cte(con, "pool_id", batch_size=5, threshold_weight=0.0, seed=42)
    assert {r["unique_id"] for r in batch} == {"10", "20", "30"}
    cand_pq = tmp_path / "id_cands.parquet"
    materialize_round_candidates(con, "pool_id", ["10"], cand_pq, min_weight=-4.0, top_k=5)
    assert con.execute(
        "SELECT unique_id_l, unique_id_r FROM read_parquet(?) ORDER BY match_weight DESC", [cand_pq.as_posix()]
    ).fetchall() == [("10", "30"), ("10", "20")]


def test_sources_unique_id_col_honored_over_row_and_review_tf_precedence(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sources[*].unique_id_col overrides __row in training/retrain/labels and tf_/first_name_ do not hijack review._source_meta."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_cust (__row BIGINT, custom_pk VARCHAR, fn VARCHAR, sn VARCHAR); INSERT INTO src_cust VALUES (1, 'pk_a', 'Alice', 'Smith'), (2, 'pk_b', 'Alice', 'Smith'), (3, 'pk_c', 'Bob', 'Jones')"
    )
    cfg = {
        **t_store.read_config(),
        "sources": [{"name": "cust", "unique_id_col": "custom_pk"}],
        "link_mode": "dedupe_only",
        "deterministic_matching_rules": ["l.sn = r.sn AND l.fn = r.fn"],
        "blocking": ["l.sn = r.sn"],
        "comparisons": [_exact("sn"), _exact("fn")],
    }
    t_store.write_config(cfg)

    prior_calls: list[dict[str, Any]] = []
    orig_prior = splink_training.estimate_probability_two_random_records_match

    def _spy_prior(*args: Any, **kw: Any) -> float:
        prior_calls.append(kw)
        return orig_prior(*args, **kw)

    monkeypatch.setattr(splink_training, "estimate_probability_two_random_records_match", _spy_prior)
    _run_job(t_store, "j_src_uid", "train_em", {"kind": "em"})
    assert len(prior_calls) > 0
    assert prior_calls[0]["unique_id_column_name"] == "custom_pk"
    with t_store.get_sqlite_session() as s:
        mv1 = s.get(ModelVersion, "v1")
        assert mv1 is not None
        assert mv1.settings_json["unique_id_column_name"] == "custom_pk"
        s.delete(mv1)
        s.add(LabelSet(id="ls_src_uid", name="SrcUidLS", kind="human"))
        s.flush()
        s.add_all(
            [
                _lbl("lsu1", "ls_src_uid", "pk_a", "pk_b", 1.0, "cust"),
                _lbl("lsu2", "ls_src_uid", "pk_a", "pk_c", 0.0, "cust"),
            ]
        )
        s.commit()

    lbl_tbl = tr_mod._register_labels_table(
        con,
        {"cust": "src_cust"},
        cfg,
        None,
        "ls_src_uid",
        [
            {
                "unique_id_l": "pk_a",
                "source_dataset_l": "cust",
                "unique_id_r": "pk_b",
                "source_dataset_r": "cust",
                "clerical_match_score": 1.0,
            }
        ],
    )
    try:
        desc = {str(r[0]): str(r[1]).upper() for r in con.execute(f'DESCRIBE "{lbl_tbl}"').fetchall()}
        assert desc.get("custom_pk_l") == "VARCHAR"
        assert desc.get("custom_pk_r") == "VARCHAR"
    finally:
        con.execute(f'DROP TABLE IF EXISTS "{lbl_tbl}"')

    _run_job(
        t_store,
        "j_src_rt",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_src_uid"},
        tr_mod.run_retrain_round_job,
    )
    with t_store.get_sqlite_session() as s:
        mv_rt = s.get(ModelVersion, "v1")
        assert mv_rt is not None
        assert mv_rt.settings_json["unique_id_column_name"] == "custom_pk"

    con.execute(
        "CREATE TABLE wide_pk_pool (tf_org_id_l DOUBLE, tf_org_id_r DOUBLE, first_name_l VARCHAR, first_name_r VARCHAR, pk_l VARCHAR, pk_r VARCHAR, join_key_l VARCHAR, join_key_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO wide_pk_pool VALUES (0.5, 0.5, 'Alice', 'Alicia', 'p1', 'p2', 'jk1', 'jk2', 0.3); "
        "CREATE TABLE wide_jk_pool (tf_org_id_l DOUBLE, tf_org_id_r DOUBLE, first_name_l VARCHAR, first_name_r VARCHAR, join_key_l VARCHAR, join_key_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO wide_jk_pool VALUES (0.5, 0.5, 'Bob', 'Bobby', 'jk10', 'jk20', 0.4);"
    )
    assert _source_meta(con, "wide_pk_pool")[2:4] == ("pk_l", "pk_r")
    assert {
        r["unique_id"]
        for r in sample_review_batch_cte(con, "wide_pk_pool", batch_size=5, threshold_weight=0.0, seed=42)
    } == {"p1", "p2"}
    assert _source_meta(con, "wide_jk_pool")[2:4] == ("join_key_l", "join_key_r")
    assert {
        r["unique_id"]
        for r in sample_review_batch_cte(con, "wide_jk_pool", batch_size=5, threshold_weight=0.0, seed=42)
    } == {"jk10", "jk20"}


def test_review_preferred_uid_multi_source_custom_pk_over_join_key(tmp_path: Path) -> None:
    """Verify preferred_uid selects custom_pk_l/r ahead of join_key_l/r in _source_meta, sampler, and candidate materializer."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE ms_pool (source_dataset_l VARCHAR, custom_pk_l VARCHAR, source_dataset_r VARCHAR, custom_pk_r VARCHAR, join_key_l VARCHAR, join_key_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ms_pool VALUES ('src_a', 'pk1', 'src_b', 'pk2', 'src_a-__-pk1', 'src_b-__-pk2', 0.4)"
        )
        assert _source_meta(con, "ms_pool", preferred_uid="custom_pk")[2:4] == ("custom_pk_l", "custom_pk_r")
        batch = sample_review_batch_cte(
            con, "ms_pool", batch_size=5, threshold_weight=0.0, seed=42, preferred_uid="custom_pk"
        )
        assert {(r["source_dataset"], r["unique_id"]) for r in batch} == {("src_a", "pk1"), ("src_b", "pk2")}

        cand_pq = tmp_path / "ms_cands.parquet"
        materialize_round_candidates(
            con, "ms_pool", [("src_a", "pk1")], cand_pq, min_weight=-4.0, top_k=5, preferred_uid="custom_pk"
        )
        assert con.execute(
            "SELECT anchor_uid, unique_id_l, unique_id_r FROM read_parquet(?)", [cand_pq.as_posix()]
        ).fetchall() == [("a:pk1", "pk1", "pk2")]
    finally:
        con.close()


def test_retrain_round_rescores_review_pool_and_updates_flip_rate(t_store: ProjectStore) -> None:
    """Verify run_retrain_round_job with round_id rescores review_pool_<in>.parquet to review_pool_<out>.parquet and updates flip metrics."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE rp (unique_id VARCHAR, fn VARCHAR, sn VARCHAR); INSERT INTO rp VALUES ('1','Alice','Smith'),('2','Alice','Smith'),('3','Bob','Jones'),('4','Bob','Smyth')"
    )
    bhash = "bhash_pool_rt"
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "rp"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
            "active_blocking_hash": bhash,
        }
    )

    pool_dir = t_store.pairs_dir / bhash / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    prev_pq = pool_dir / "review_pool_v1.parquet"
    pq.write_table(
        pa.table(
            {
                "unique_id_l": ["1", "3"],
                "unique_id_r": ["2", "4"],
                "source_dataset_l": ["default", "default"],
                "source_dataset_r": ["default", "default"],
                "match_weight": [-10.0, 10.0],
            }
        ),
        prev_pq,
    )

    with t_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash=bhash,
                applied=True,
                threshold_weight=0.0,
                settings_json={
                    "link_type": "dedupe_only",
                    "unique_id_column_name": "unique_id",
                    "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
                    "comparisons": [_exact("sn"), _exact("fn")],
                },
            )
        )
        s.add(LabelSet(id="ls_pool_rt", name="PoolRT", kind="human"))
        s.flush()
        s.add_all([_lbl("lp1", "ls_pool_rt", "1", "2", 1.0, "rp"), _lbl("lp2", "ls_pool_rt", "3", "4", 0.0, "rp")])
        s.add(ReviewRound(id="rnd_rt", label_set_id="ls_pool_rt", model_in_version="v1", status="in_progress"))
        s.commit()

    _run_job(
        t_store,
        "j_rt_pool",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_pool_rt", "round_id": "rnd_rt"},
        tr_mod.run_retrain_round_job,
    )

    nxt_pq = pool_dir / "review_pool_v2.parquet"
    assert nxt_pq.is_file()
    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        rnd = s.get(ReviewRound, "rnd_rt")
        assert mv2 is not None
        assert rnd is not None
        assert rnd.status == "completed"
        assert rnd.model_out_version == "v2"
        expected_flips, expected_rate = compute_pool_flip_rate(
            con, prev_pq, nxt_pq, threshold_weight=float(mv2.threshold_weight or 0.0)
        )
        assert expected_flips >= 1
        assert expected_rate > 0.0
        assert rnd.pool_pair_flips == expected_flips
        assert rnd.pool_flip_rate == pytest.approx(expected_rate)


def test_review_sampler_and_candidates_normalize_source_prefixes_case_insensitively(tmp_path: Path) -> None:
    """Verify sample_review_batch_cte and materialize_round_candidates match mixed-case/prefixed source_dataset while keeping UID case intact."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE norm_pool (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO norm_pool VALUES "
            "('1', 'Sales_A', '2', 'NORM_Sales_B', 0.1, 0.52), "
            "('3', 'Sales_A', 'PK_4', 'SRC_Sales_B', 3.5, 0.92), "
            "('pk_4', 'Sales_B', '5', 'Sales_A', 0.3, 0.56)"
        )
        batch = sample_review_batch_cte(
            con,
            "norm_pool",
            batch_size=10,
            threshold_weight=0.0,
            seed=42,
            seen_uids=["src_sales_a:1", "SALES_B:2", "sales_b:PK_4"],
            suspicious_uids=["NORM_SALES_A:3"],
        )
        by_uid = {(r["source_dataset"], r["unique_id"]): r for r in batch}
        cand_pq = tmp_path / "mixed_case_cands.parquet"
        materialize_round_candidates(con, "norm_pool", ["SRC_Sales_A:3"], cand_pq, min_weight=-4.0, top_k=5)
        cands = con.execute(
            "SELECT anchor_uid, unique_id_l, unique_id_r FROM read_parquet(?)", [cand_pq.as_posix()]
        ).fetchall()

        assert ("Sales_A", "1") not in by_uid
        assert ("NORM_Sales_B", "2") not in by_uid
        assert by_uid[("Sales_A", "3")]["stratum"] == "suspicious"
        assert ("Sales_B", "pk_4") in by_uid
        assert ("SRC_Sales_B", "PK_4") not in by_uid
        assert cands == [("Sales_A:3", "3", "PK_4")]
    finally:
        con.close()


def test_colon_uid_with_populated_source_dataset_and_anchor_prefix_strip(tmp_path: Path) -> None:
    """Verify bare colon UIDs match when source_dataset_l/r is populated and anchor_uid strips src_/norm_ case-insensitively."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE colon_src_pool (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO colon_src_pool VALUES "
            "('urn:100', 'src_People', 'urn:200', 'src_People', 0.2, 0.55), "
            "('urn:100', 'NORM_People', 'urn:300', 'NORM_People', 2.0, 0.80), "
            "('urn:400', 'src_People', 'urn:500', 'src_People', 1.5, 0.75)"
        )
        batch = sample_review_batch_cte(
            con,
            "colon_src_pool",
            batch_size=10,
            threshold_weight=0.0,
            seed=42,
            seen_uids=["urn:100"],
            suspicious_uids=["urn:400"],
        )
        by_uid = {r["unique_id"]: r for r in batch}
        assert "urn:100" not in by_uid
        assert by_uid["urn:400"]["stratum"] == "suspicious"

        cand_pq = tmp_path / "colon_src_cands.parquet"
        materialize_round_candidates(con, "colon_src_pool", ["urn:100"], cand_pq, min_weight=-4.0, top_k=1)
        top1 = con.execute("SELECT anchor_uid, unique_id_r FROM read_parquet(?)", [cand_pq.as_posix()]).fetchall()
        assert top1 == [("People:urn:100", "urn:300")]

        materialize_round_candidates(con, "colon_src_pool", ["urn:100"], cand_pq, min_weight=-4.0, top_k=10)
        all_rows = con.execute(
            "SELECT anchor_uid, unique_id_r FROM read_parquet(?) ORDER BY match_weight DESC", [cand_pq.as_posix()]
        ).fetchall()
        assert all_rows == [("People:urn:100", "urn:300"), ("People:urn:100", "urn:200")]
    finally:
        con.close()


@pytest.mark.asyncio
async def test_interleaved_strata_and_pair_fallback_after_uid_exhaustion(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify 70/20/10 prefix interleaving and pair-level fallback after UID exhaustion."""
    con = temp_project_store.get_duckdb_connection()
    rows = [
        *((str(i), str(i + 100), 0.05 * (i % 5)) for i in range(1, 25)),
        *((str(i), str(i + 100), 4.5) for i in range(30, 42)),
        ("90", "190", 3.2),
        ("91", "191", -3.1),
    ]
    con.execute("CREATE TABLE mix_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
    con.executemany("INSERT INTO mix_pool VALUES (?, ?, ?)", rows)
    raw = sample_review_batch_cte(
        con, "mix_pool", batch_size=20, threshold_weight=0.0, suspicious_uids=["90", "91"], seed=42
    )
    dedup, _ = dedup_and_format_batch(raw, 10)
    strata = [r["stratum"] for r in dedup]
    assert len(dedup) == 10
    assert strata.count("uncertain") == 7
    assert strata.count("stratified") == 2
    assert strata.count("suspicious") == 1

    con.execute(
        "CREATE TABLE src_tri (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_tri VALUES ('1','c1'),('2','c1'),('3','c2');"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',0.1),('2','3',0.2),('1','3',0.3);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "tri", "truth_col": "cluster"}],
            "link_mode": "dedupe_only",
        }
    )
    ls_id = (await client.post("/api/v1/review/label-sets", json={"name": "Tri", "kind": "human"})).json()["id"]
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h_tri",
                applied=True,
                threshold_weight=0.0,
                settings_json={"link_type": "dedupe_only"},
            )
        )
        s.commit()

    sampled_pairs: list[str] = []
    for _ in range(3):
        r = await client.post("/api/v1/review/rounds", json={"label_set_id": ls_id, "sample_size": 1})
        assert r.status_code == 200
        assert r.json()["labeled_count"] == 0
        sampled_pairs.extend(r.json()["record_ids"])
    assert len(set(sampled_pairs)) == 3
    exhausted_res = await client.post("/api/v1/review/rounds", json={"label_set_id": ls_id, "sample_size": 1})
    assert exhausted_res.status_code == 422


@pytest.mark.asyncio
async def test_human_preserved_autolabel_pool_charts_and_imported_label_merge(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify human-preserving auto-label, round re-label count dedup, pool-backed charts, and imported label merge."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_tri (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_tri VALUES ('1','c1'),('2','c1'),('3','c2'),('4','c1');"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "tri", "truth_col": "cluster"}],
            "link_mode": "dedupe_only",
            "active_blocking_hash": "h_tri",
        }
    )
    ls_id = (await client.post("/api/v1/review/label-sets", json={"name": "Tri", "kind": "human"})).json()["id"]
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h_tri",
                applied=True,
                threshold_weight=0.0,
                settings_json={"link_type": "dedupe_only"},
            )
        )
        s.add(
            ModelVersion(
                version="v0002",
                kind="retrain_round",
                blocking_hash="h_tri",
                applied=False,
                threshold_weight=0.0,
                settings_json={"link_type": "dedupe_only"},
                metrics_json={"f1": 0.91},
            )
        )
        s.add(
            ReviewRound(
                id="rr_hum",
                label_set_id=ls_id,
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["1:2", "2:3"],
            )
        )
        s.commit()

    await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": ls_id,
            "round_id": "rr_hum",
            "uid_l": "1",
            "src_l": "src_tri",
            "uid_r": "2",
            "src_r": "src_tri",
            "clerical_match_score": 0.0,
        },
    )
    r_al = await client.post("/api/v1/review/rounds/rr_hum/auto-label")
    assert r_al.status_code == 200
    assert r_al.json()["labeled_count"] == 2
    with temp_project_store.get_sqlite_session() as s:
        scores = {
            (lbl.uid_l, lbl.uid_r): lbl.clerical_match_score
            for lbl in s.scalars(select(Label).where(Label.round_id == "rr_hum")).all()
        }
    assert scores == {("1", "2"): 0.0, ("2", "3"): 0.0}

    await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": ls_id,
            "round_id": "rr_hum",
            "uid_l": "2",
            "src_l": "default",
            "uid_r": "1",
            "src_r": "default",
            "clerical_match_score": 1.0,
        },
    )
    rr_list = (await client.get("/api/v1/review/rounds")).json()
    assert next(r["labeled_count"] for r in rr_list if r["id"] == "rr_hum") == 2

    pool_pq = temp_project_store.project_dir / "pairs" / "h_tri" / "pool" / "review_pool_v0002.parquet"
    pool_pq.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 2.1 AS match_weight, 0.81 AS match_probability) TO '{pool_pq.as_posix()}' (FORMAT PARQUET)"
    )
    hist_res = await client.get("/api/v1/charts/match_weights_histogram", params={"model_version": "v0002"})
    assert hist_res.status_code == 200
    r_kpi2 = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v0002"})
    assert r_kpi2.status_code == 200
    assert r_kpi2.json()["evaluation_source"] == "clerical_labels"
    assert r_kpi2.json()["f1"] == pytest.approx(1.0)

    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_imp_m", name="ImpMerge", kind="imported"))
        s.flush()
        s.add(
            Label(
                label_set_id="ls_imp_m",
                uid_l="3",
                src_l="tri",
                uid_r="4",
                src_r="tri",
                clerical_match_score=0.0,
                reviewer="imported",
                queue_source="imported",
            )
        )
        s.commit()
        merged_rows = load_sqlite_label_rows(s, ls_id)
    assert any((str(r[0]), str(r[1])) == ("3", "4") for r in merged_rows)


@pytest.mark.asyncio
async def test_cte_queue_pair_dedup_largest_remainder_global_uncertain_spillover_and_suspicious_bridge(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify #16/#30 undirected pair dedup, Hamilton quotas, global uncertain rank, proportional spillover, and suspicious >=th priority."""
    con = temp_project_store.get_duckdb_connection()
    disjoint_rows = [
        *((str(i), str(i + 200), 0.02 * i) for i in range(1, 25)),
        *((str(i), str(i + 200), 4.5 + 0.1 * (i % 4)) for i in range(30, 50)),
        *((str(i), str(i + 200), 3.0 + 0.1 * (i - 60)) for i in range(60, 68)),
    ]
    con.execute("CREATE TABLE q_disjoint (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
    con.executemany("INSERT INTO q_disjoint VALUES (?, ?, ?)", disjoint_rows)
    susp_list = [str(i) for i in range(60, 68)]

    expected_quotas = {1: (1, 0, 0), 3: (2, 1, 0), 5: (4, 1, 0), 7: (5, 1, 1), 10: (7, 2, 1), 15: (11, 3, 1)}
    for n, exp_q in expected_quotas.items():
        b_n = sample_review_batch_cte(
            con, "q_disjoint", batch_size=n, threshold_weight=0.0, suspicious_uids=susp_list, seed=42
        )
        dedup_n, _ = dedup_and_format_batch(b_n, n)
        assert len(b_n) == n
        assert len(dedup_n) == n
        st_n = [r["stratum"] for r in b_n]
        assert (st_n.count("uncertain"), st_n.count("stratified"), st_n.count("suspicious")) == exp_q

    b_custom_1 = sample_review_batch_cte(
        con,
        "q_disjoint",
        batch_size=1,
        threshold_weight=0.0,
        mix_uncertain=0.1,
        mix_random=0.9,
        mix_suspicious=0.0,
        seed=42,
        dedup_pairs=True,
    )
    assert [r["stratum"] for r in b_custom_1] == ["stratified"]

    b_spill_50 = sample_review_batch_cte(
        con, "q_disjoint", batch_size=50, threshold_weight=0.0, suspicious_uids=None, seed=42, dedup_pairs=True
    )
    st_50 = [r["stratum"] for r in b_spill_50]
    assert len(b_spill_50) == 50
    assert (st_50.count("uncertain"), st_50.count("stratified"), st_50.count("suspicious")) == (39, 11, 0)

    con.execute("CREATE TABLE gap_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
    con.executemany(
        "INSERT INTO gap_pool VALUES (?, ?, ?)",
        [*((f"g{i}", f"h{i}", round(2.0 + 0.1 * i, 2)) for i in range(1, 31)), ("s1", "t1", 3.5)],
    )
    b_gap = sample_review_batch_cte(
        con, "gap_pool", batch_size=10, threshold_weight=0.0, suspicious_uids=["s1"], seed=42, dedup_pairs=True
    )
    st_gap = [r["stratum"] for r in b_gap]
    assert (st_gap.count("uncertain"), st_gap.count("stratified"), st_gap.count("suspicious")) == (7, 2, 1)

    con.execute(
        "CREATE TABLE susp_pri (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO susp_pri VALUES ('bridge', 'cluster_B', 8.0), ('bridge', 'noise', -0.1), ('neg_susp', 'other', -9.9), "
        "('u1','v1',0.1),('u2','v2',0.2),('u3','v3',0.3),('u4','v4',0.4),('u5','v5',0.5),('u6','v6',0.6),('u7','v7',0.7),('s1','t1',4.1),('s2','t2',4.2);"
    )
    b_susp = sample_review_batch_cte(
        con,
        "susp_pri",
        batch_size=10,
        threshold_weight=0.0,
        suspicious_uids=["bridge", "neg_susp"],
        seed=42,
        dedup_pairs=True,
    )
    susp_rows = [r for r in b_susp if r["stratum"] == "suspicious"]
    assert len(susp_rows) == 1
    assert susp_rows[0]["unique_id"] == "bridge"
    assert susp_rows[0]["best_candidate_id"] == "cluster_B"

    con.execute("CREATE TABLE src_low (unique_id VARCHAR); INSERT INTO src_low VALUES ('1'), ('2');")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "low"}],
            "link_mode": "dedupe_only",
            "active_blocking_hash": "h_low",
        }
    )
    ls_low = (await client.post("/api/v1/review/label-sets", json={"name": "LowMW", "kind": "human"})).json()["id"]
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h_low",
                applied=True,
                threshold_weight=0.0,
                settings_json={"link_type": "dedupe_only"},
            )
        )
        s.commit()
    pool_low = temp_project_store.project_dir / "pairs" / "h_low" / "pool" / "review_pool_v0001.parquet"
    pool_low.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [-12.5], "match_probability": [0.0002]}),
        pool_low,
    )
    r_low = await client.post("/api/v1/review/rounds", json={"label_set_id": ls_low, "sample_size": 1})
    assert r_low.status_code == 200
    rr_low_id = r_low.json()["id"]
    cand_low = temp_project_store.project_dir / "review" / f"round_{rr_low_id}_candidates.parquet"
    assert cand_low.is_file()
    assert con.execute("SELECT unique_id_l, unique_id_r FROM read_parquet(?)", [cand_low.as_posix()]).fetchall() == [
        ("1", "2")
    ]


@given(
    batch_size=st.integers(min_value=1, max_value=200),
    w_unc=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    w_rnd=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    w_sus=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=capped_examples(80), deadline=None)
def test_property_apportion_batch_quotas_hamilton_invariants(
    batch_size: int, w_unc: float, w_rnd: float, w_sus: float
) -> None:
    """Phase 2 Property: Largest-Remainder quota apportionment sums to batch_size, respects zero weights, and satisfies Hamilton's quota rule."""
    quotas, weights = apportion_batch_quotas(batch_size, w_unc, w_rnd, w_sus)
    assert sum(quotas) == batch_size
    assert all(q >= 0 for q in quotas)
    for q, w in zip(quotas, weights, strict=True):
        if w == 0.0:
            assert q == 0
        else:
            assert abs(q - batch_size * w) < 1.0 + 1e-12


@given(
    pairs=st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=30),
            st.integers(min_value=1, max_value=30),
            st.floats(min_value=-8.0, max_value=8.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=2,
        max_size=45,
    ),
    batch_size=st.integers(min_value=1, max_value=20),
    seed=st.integers(min_value=1, max_value=5000),
    susp_count=st.integers(min_value=0, max_value=5),
)
@settings(max_examples=capped_examples(25), deadline=None)
def test_property_review_batch_cte_dedup_determinism_and_no_self_pairs(
    pairs: list[tuple[int, int, float]], batch_size: int, seed: int, susp_count: int
) -> None:
    """Phase 2 Property: sample_review_batch_cte is seed-deterministic, excludes self-pairs, deduplicates undirected pairs, and respects batch_size."""
    con = duckdb.connect(":memory:")
    try:
        con.register(
            "prop_pool",
            pa.table(
                {
                    "unique_id_l": pa.array([str(p[0]) for p in pairs], type=pa.string()),
                    "unique_id_r": pa.array([str(p[1]) for p in pairs], type=pa.string()),
                    "match_weight": pa.array([p[2] for p in pairs], type=pa.float64()),
                }
            ),
        )
        susp = [str(i) for i in range(1, susp_count + 1)]
        b1 = sample_review_batch_cte(
            con,
            "prop_pool",
            batch_size=batch_size,
            threshold_weight=0.0,
            seed=seed,
            suspicious_uids=susp,
            dedup_pairs=True,
        )
        b2 = sample_review_batch_cte(
            con,
            "prop_pool",
            batch_size=batch_size,
            threshold_weight=0.0,
            seed=seed,
            suspicious_uids=susp,
            dedup_pairs=True,
        )
        assert b1 == b2
        assert len(b1) <= batch_size
        anchors = [(r["source_dataset"], r["unique_id"]) for r in b1]
        assert len(anchors) == len(set(anchors))
        undirected = [
            tuple(sorted(((r["source_dataset"], r["unique_id"]), (r["best_candidate_src"], r["best_candidate_id"]))))
            for r in b1
        ]
        assert len(undirected) == len(set(undirected))
        assert all(
            (r["source_dataset"], r["unique_id"]) != (r["best_candidate_src"], r["best_candidate_id"]) for r in b1
        )
    finally:
        con.close()


@pytest.mark.parametrize(
    ("bs", "w0", "w1", "w2", "exp_q", "exp_ws"),
    [
        (5, -0.5, 0.5, 0.5, (0, 3, 2), (0.0, 0.5, 0.5)),
        (5, 0.5, -0.5, 0.5, (3, 0, 2), (0.5, 0.0, 0.5)),
        (5, 0.5, 0.5, -0.5, (3, 2, 0), (0.5, 0.5, 0.0)),
        (5, 0.0, 0.0, 0.0, (5, 0, 0), (1.0, 0.0, 0.0)),
        (0, 0.7, 0.2, 0.1, (0, 0, 0), (0.7, 0.2, 0.1)),
        (-3, 0.7, 0.2, 0.1, (0, 0, 0), (0.7, 0.2, 0.1)),
        (7, 1e308, 0.5e308, 0.25e308, (4, 2, 1), (4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0)),
        (7, 1e150, 0.5e150, 0.25e150, (4, 2, 1), (4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0)),
    ],
)
def test_apportion_batch_quotas_edge_weights_and_sizes(
    bs: int, w0: float, w1: float, w2: float, exp_q: tuple[int, int, int], exp_ws: tuple[float, float, float]
) -> None:
    """Verify negative/zero/huge weights and non-positive batch_size handling in apportion_batch_quotas."""
    quotas, ws = apportion_batch_quotas(bs, w0, w1, w2)
    assert quotas == exp_q
    assert ws == pytest.approx(exp_ws, rel=1e-12)


def test_sampling_extensionless_parquet_seen_uids_and_seen_pairs(tmp_path: Path) -> None:
    """Verify extensionless parquet read, default-src seen_uids, and default/None seen_pairs exclusion."""
    con = duckdb.connect(":memory:")
    try:
        no_ext = tmp_path / "pool_no_ext"
        pq.write_table(
            pa.table(
                {
                    "source_dataset_l": ["other", "other", "other"],
                    "unique_id_l": ["1", "3", "5"],
                    "source_dataset_r": ["other", "other", "other"],
                    "unique_id_r": ["2", "4", "6"],
                    "match_weight": [0.2, 0.4, 0.6],
                }
            ),
            no_ext,
        )
        assert (
            sample_review_batch_cte(con, no_ext, batch_size=0, threshold_weight=0.0, seen_uids=[("a", "1", "extra")])
            == []
        )
        assert sample_review_batch_cte(con, no_ext, batch_size=-2, threshold_weight=0.0) == []

        seen_u: list[Any] = [("default", "1"), ("src_a", "2"), ("a", "99", "extra")]
        res_u = sample_review_batch_cte(
            con, no_ext, batch_size=10, threshold_weight=0.0, seen_uids=seen_u, dedup_pairs=True
        )
        got_u = {(r["source_dataset"], r["unique_id"]) for r in res_u}
        assert ("other", "1") not in got_u
        assert ("other", "2") in got_u

        con.execute(
            "CREATE TABLE pool_def (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO pool_def VALUES ('3', '4', 0.2), ('5', '6', 0.4);"
        )
        res_p = sample_review_batch_cte(
            con,
            "pool_def",
            batch_size=10,
            threshold_weight=0.0,
            seen_pairs=[(None, "3", "", "4"), ("x", "y", "z")],
            dedup_pairs=True,
        )
        assert {(r["unique_id"], r["best_candidate_id"]) for r in res_p} == {("5", "6")}
    finally:
        con.close()


def test_sampling_batch_mix_zero_strata_spillover_and_fallback() -> None:
    """Verify w_unc=0, w_str=0, w_sus=0, unc_share spillover, and fb=1/fb=2 fallback ordering."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE pool_mix (source_dataset_l VARCHAR, unique_id_l VARCHAR, "
            "source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
        )
        rows = [("a", f"u{i:02d}", "b", f"v{i:02d}", -2.0 + 0.2 * i) for i in range(20)]
        con.executemany("INSERT INTO pool_mix VALUES (?, ?, ?, ?, ?)", rows)

        b_no_unc = sample_review_batch_cte(
            con,
            "pool_mix",
            batch_size=6,
            mix_uncertain=0.0,
            mix_random=0.5,
            mix_suspicious=0.5,
            suspicious_uids=["a:u00"],
        )
        assert {r["stratum"] for r in b_no_unc} == {"stratified", "suspicious"}

        b_no_str = sample_review_batch_cte(
            con,
            "pool_mix",
            batch_size=6,
            mix_uncertain=0.5,
            mix_random=0.0,
            mix_suspicious=0.5,
            suspicious_uids=["a:u00"],
        )
        assert {r["stratum"] for r in b_no_str} == {"uncertain", "suspicious"}

        b_no_sus = sample_review_batch_cte(
            con,
            "pool_mix",
            batch_size=6,
            mix_uncertain=0.5,
            mix_random=0.5,
            mix_suspicious=0.0,
            suspicious_uids=["a:u00"],
        )
        assert "suspicious" not in {r["stratum"] for r in b_no_sus}

        b_only_sus = sample_review_batch_cte(
            con, "pool_mix", batch_size=4, mix_uncertain=0.0, mix_random=0.0, mix_suspicious=1.0, dedup_pairs=True
        )
        assert len(b_only_sus) == 4
        assert all(r["stratum"] == "stratified" for r in b_only_sus)

        b_spill = sample_review_batch_cte(
            con, "pool_mix", batch_size=10, mix_uncertain=0.8, mix_random=0.2, mix_suspicious=0.5, dedup_pairs=True
        )
        assert len(b_spill) == 10
        assert sum(1 for r in b_spill if r["stratum"] == "uncertain") == 8
        assert sum(1 for r in b_spill if r["stratum"] == "stratified") == 2

        b_fb1 = sample_review_batch_cte(
            con,
            "pool_mix",
            batch_size=10,
            mix_uncertain=0.6,
            mix_random=0.3,
            mix_suspicious=0.1,
            suspicious_uids=[f"a:u{i:02d}" for i in range(18)],
            dedup_pairs=True,
        )
        assert len(b_fb1) == 10
        assert sum(1 for r in b_fb1 if r["stratum"] == "suspicious") == 8
    finally:
        con.close()


def test_materialize_round_candidates_nan_inf_and_default_source_anchors(tmp_path: Path) -> None:
    """Verify min_weight=nan/+inf handling and default vs non-default anchor formatting."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cand_mw (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO cand_mw VALUES ('1', '2', -3.5), ('1', '3', -4.5), ('1', '4', 5.0);"
        )
        nan_pq = tmp_path / "cand_nan.parquet"
        materialize_round_candidates(con, "cand_mw", ["1"], nan_pq, min_weight=float("nan"))
        assert con.execute(
            f"SELECT unique_id_r FROM read_parquet('{nan_pq.as_posix()}') ORDER BY match_weight DESC"
        ).fetchall() == [("4",), ("2",)]

        inf_pq = tmp_path / "cand_inf.parquet"
        materialize_round_candidates(con, "cand_mw", ["1"], inf_pq, min_weight=float("inf"))
        assert con.execute(f"SELECT COUNT(*) FROM read_parquet('{inf_pq.as_posix()}')").fetchone() == (0,)

        con.execute(
            "CREATE TABLE cand_mix_src (source_dataset_l VARCHAR, unique_id_l VARCHAR, "
            "source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO cand_mix_src VALUES "
            "('default', '1', 'src_a', '2', 4.0), ('src_a', '3', 'default', '1', 3.0), "
            "('src_a', '1', 'src_b', '4', 2.0), ('src_b', '5', 'src_a', '1', 1.0);"
        )
        mix_pq = tmp_path / "cand_mix_src.parquet"
        materialize_round_candidates(con, "cand_mix_src", ["src_a:1", "default:1"], mix_pq, min_weight=-4.0)
        anchors = con.execute(
            f"SELECT anchor_uid, match_weight FROM read_parquet('{mix_pq.as_posix()}') ORDER BY match_weight DESC"
        ).fetchall()
        assert anchors == [("1", 4.0), ("1", 3.0), ("a:1", 2.0), ("a:1", 1.0)]

        def_pq = tmp_path / "cand_def_comp.parquet"
        materialize_round_candidates(con, "cand_mw", ["default:2", "default:4"], def_pq, min_weight=-4.0)
        def_anchors = con.execute(
            f"SELECT anchor_uid, unique_id_l, unique_id_r FROM read_parquet('{def_pq.as_posix()}') ORDER BY anchor_uid"
        ).fetchall()
        assert def_anchors == [("2", "1", "2"), ("4", "1", "4")]
    finally:
        con.close()


def test_sampling_seen_uids_pairs_cache_and_suspicious_helpers(t_store: ProjectStore) -> None:
    """Verify sampling seen-UID/pair collection, round-pair cache, and suspicious UID extraction."""
    from types import SimpleNamespace

    import fused_engine.api.routers.review_rounds.sampling as samp_mod

    seen: set[str] = set()
    samp_mod._add_seen_uid(seen, "u1", "DEFAULT", {"crm", "default"})
    assert {"u1", "default:u1", "DEFAULT:u1", "crm:u1", "src_crm:u1"} <= seen
    assert "default:u1" in seen
    assert "src_default:u1" not in seen

    seen_ms: set[str] = set()
    samp_mod._add_seen_uid(seen_ms, "u2", "src_erp", {"crm", "erp"})
    assert "erp:u2" in seen_ms
    assert "u2" not in seen_ms

    cache: dict[str, set[tuple[str | None, str, str | None, str]]] = {}
    assert samp_mod._cached_round_pairs(None, None, "r1", None, cache) == set()
    assert samp_mod._cached_round_pairs(None, t_store, None, None, cache) == set()
    assert cache == {}
    cache["r_hit"] = {("a", "1", "b", "2")}
    assert samp_mod._cached_round_pairs(None, t_store, "r_hit", None, cache) == {("a", "1", "b", "2")}
    assert samp_mod._cached_round_pairs(None, t_store, "r_miss", None, None) == set()

    rnds = [SimpleNamespace(id="r_hit", record_ids_json=["src_a:1", "orphan_u", "erp:3:crm:4"])]
    lbls = [("crm", "10", None, "20"), SimpleNamespace(src_l="z", uid_l="30", src_r="a", uid_r="5")]
    suids = samp_mod._collect_seen_uids(rnds, lbls, known_sources=["erp", "crm"], known_uids={"99"})
    assert {"erp:3", "crm:4", "orphan_u", "crm:10", "20", "z:30", "a:5"} <= suids
    assert "10" not in suids

    assert samp_mod._collect_seen_pairs([], [("x", "1", "y", "2")]) == [("x", "1", "y", "2")]
    assert samp_mod._collect_seen_pairs(
        [SimpleNamespace(id="r1", record_ids_json=["p:1:q:2", "10:20"])], [], known_sources=["p", "q"]
    ) == [("default", "10", "default", "20"), ("p", "1", "q", "2")]
    spairs = samp_mod._collect_seen_pairs(
        [SimpleNamespace(id="r_hit", record_ids_json=["99", "a:1:b:2"])],
        [("b", "2", "a", "1"), SimpleNamespace(src_l=None, uid_l="8", src_r="c", uid_r="7")],
        known_sources=["a", "b"],
        known_uids={"99"},
    )
    assert ("a", "1", "b", "2") in spairs
    assert ("c", "7", "default", "8") in spairs

    assert samp_mod._collect_suspicious_uids(None) == []
    assert (
        samp_mod._collect_suspicious_uids(
            ModelVersion(version="v1", kind="em", metrics_json={"suspicious_uids": "bad", "cluster_metrics": "bad"})
        )
        == []
    )
    mv_bridge = ModelVersion(
        version="v2",
        kind="em",
        metrics_json={
            "suspicious_uids": [1],
            "cluster_metrics": {"suspicious_clusters": ["bad", {"bridge_edges": [["u1", "u2"], ["solo"], 123]}]},
        },
    )
    assert samp_mod._collect_suspicious_uids(mv_bridge) == ["1", "u1", "u2"]
    assert samp_mod._canon_batch_src(None) == "default"
    assert samp_mod._canon_batch_src("norm_src_input_") == "default"


def test_sampling_parquet_discovery_incremental_and_fallback_union(t_store: ProjectStore, tmp_path: Path) -> None:
    """Verify version-scoped parquet discovery, incremental edge filtering, and schema-union fallback."""
    import fused_engine.api.routers.review_rounds.sampling as samp_mod

    p_dir = t_store.pairs_dir / "h1"
    (p_dir / "pool").mkdir(parents=True, exist_ok=True)
    (p_dir / "scored" / "v1").mkdir(parents=True, exist_ok=True)
    (p_dir / "scored" / "v1" / "v1").mkdir(parents=True, exist_ok=True)
    (p_dir / "scored" / "v99").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [0.2]}),
        p_dir / "pool" / "review_pool_v1.parquet",
    )
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [0.2]}),
        p_dir / "scored" / "v1" / "scored_v1.parquet",
    )
    pq.write_table(
        pa.table({"unique_id_l": ["5"], "unique_id_r": ["6"], "match_weight": [0.3]}),
        p_dir / "scored" / "v0001.parquet",
    )
    pq.write_table(
        pa.table({"unique_id_l": ["11"], "unique_id_r": ["12"], "match_weight": [0.4]}),
        p_dir / "scored" / "v1" / "v1" / "part-0.parquet",
    )
    pq.write_table(pa.table({"unique_id_l": pa.array([], type=pa.string())}), p_dir / "scored" / "v1" / "empty.parquet")
    pq.write_table(
        pa.table({"unique_id_l": ["9"], "unique_id_r": ["10"], "match_weight": [1.0]}),
        p_dir / "scored" / "v1" / "incremental_edges.parquet",
    )
    pq.write_table(
        pa.table({"unique_id_l": ["7"], "unique_id_r": ["8"], "match_weight": [1.0]}),
        p_dir / "scored" / "v99" / "incremental_edges.parquet",
    )

    t_store.update_config(lambda c: c.update({"active_blocking_hash": "h1"}))
    assert samp_mod._discover_pair_parquets(t_store, "v2") == ([], [])
    pools_v1, scored_v1 = samp_mod._discover_pair_parquets(t_store, "v1")
    assert len(pools_v1) == 1
    assert any(p.endswith("scored_v1.parquet") for p in scored_v1)
    assert any(p.endswith("v0001.parquet") for p in scored_v1)

    with ProjectStore(":memory:", in_memory=True) as mem:
        mem.initialize_layout("MemDisc")
        assert samp_mod._discover_pair_parquets(mem, "v1") == ([], [])

    con = t_store.get_duckdb_connection()
    pool_pre, cand_pre = samp_mod._resolve_active_pool_sources(con, t_store, "v1")
    assert len(pool_pre) == 2
    assert len(cand_pre) == 4
    inc_only = samp_mod._find_incremental_edge_parquets(t_store, "v1", [])
    assert len(inc_only) == 1
    assert "v99" not in inc_only[0]

    # When only incremental_edges exists in scored, cand_src includes pool parquets too
    (p_dir / "scored" / "v1" / "scored_v1.parquet").unlink()
    (p_dir / "scored" / "v0001.parquet").unlink()
    (p_dir / "scored" / "v1" / "v1" / "part-0.parquet").unlink()
    pool_src, cand_src = samp_mod._resolve_active_pool_sources(con, t_store, "v1")
    assert len(pool_src) == 2
    assert len(cand_src) == 2

    # _fallback_raw_parquet_pairs with union_by_name across mismatched schemas
    f1, f2 = tmp_path / "fb1.parquet", tmp_path / "fb2.parquet"
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "extra_a": [1]}), f1)
    pq.write_table(pa.table({"unique_id_l": ["3"], "unique_id_r": ["4"], "extra_b": [2]}), f2)
    assert samp_mod._fallback_raw_parquet_pairs(con, [str(f1), str(f2)], None, 5) == ["1:2", "3:4"]
    samp_mod._prune_completed_round_candidates(
        t_store, [ReviewRound(id="no_cand_file", label_set_id="ls", model_in_version="v1", status="completed")]
    )


@pytest.mark.asyncio
async def test_sampling_oasis_guards_ltt_exhausted_and_topup_size(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify OASIS nan/missing-col fallbacks, exhausted LTT post-sample 422, and 4-1 top-up arithmetic."""
    import fused_engine.api.routers.review_rounds.sampling as samp_mod
    from fused_engine.errors import FuseProblemError
    from fused_engine.schemas import ReviewRoundCreateRequest

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE bad_pool (foo VARCHAR); INSERT INTO bad_pool VALUES ('x')")
    assert samp_mod._pool_source_cols(con, 123) is None
    assert samp_mod._describe_pool_source(con, "bad_pool") is None
    with (
        pytest.raises(FuseProblemError, match="clerical"),
        samp_mod._ltt_filtered_pool_source(con, "bad_pool", (0.2, 0.8), None),
    ):
        pass

    req4 = ReviewRoundCreateRequest(label_set_id="ls_t", sample_size=4, sampling_strategy="oasis")
    assert samp_mod._run_active_oasis_sample(con, "bad_pool", req4, 0.0, 42, set(), [], None) is None
    assert samp_mod._run_active_oasis_sample(con, "bad_pool", req4, float("nan"), 42, set(), [], None) is None

    con.execute(
        "CREATE TABLE nan_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO nan_pool VALUES ('1', '2', 'nan'::DOUBLE, 'nan'::DOUBLE)"
    )
    assert samp_mod._run_active_oasis_sample(con, "nan_pool", req4, 0.0, 42, set(), [], None) is None
    meta_nan = samp_mod._describe_pool_source(con, "nan_pool")
    assert meta_nan is not None
    assert samp_mod._sample_oasis_pass(con, meta_nan, 2, 0.5, 42, {"1"}, []) == []

    # 1 pair without seen UID ('1') + 3 more pairs anchored at '1' -> pass 1 yields 1 pair, top-up passes batch_size = 4 - 1 = 3
    con.execute(
        "CREATE TABLE src_top (unique_id VARCHAR); INSERT INTO src_top VALUES ('1'), ('2'), ('3'), ('4'), ('5'), ('6'), ('7'), ('8')"
    )
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO review_pool VALUES ('1','2',0.1,0.52), ('1','4',0.2,0.54), ('1','6',0.3,0.56), ('1','8',0.4,0.58), ('3','5',0.15,0.53)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "top", "unique_id_col": "unique_id"}],
            "ltt": {"enabled": True, "certified": 0, "lower_threshold": 0.4, "upper_threshold": 0.7},
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_top4", name="Top4", kind="human"))
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h_t4", threshold_weight=0.0, applied=True))
        s.add(
            ReviewRound(
                id="rr_t1", label_set_id="ls_top4", model_in_version="v1", status="completed", record_ids_json=["1:2"]
            )
        )
        s.commit()

    r_cte4 = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_top4", "sample_size": 4})
    assert r_cte4.status_code == 200
    assert len(r_cte4.json()["record_ids"]) == 4

    # LTT band has matching row in pool ('1':'2' at 0.52), but all rows in band are already seen -> post-sample 422 LTT_CLERICAL_ZONE_EMPTY
    con.execute("DELETE FROM review_pool; INSERT INTO review_pool VALUES ('1','2',0.1,0.52)")
    r_ltt_exh = await client.post(
        "/api/v1/review/rounds", json={"label_set_id": "ls_top4", "sample_size": 1, "ltt_clerical_only": True}
    )
    assert (r_ltt_exh.status_code, r_ltt_exh.json()["code"]) == (422, "LTT_CLERICAL_ZONE_EMPTY")
    assert samp_mod._round_candidates_min_weight(3.0, [{"match_weight": None}, {"match_weight": float("nan")}]) == -4.0
    samp_mod._materialize_round_candidates_safe(
        con, temp_project_store, "bad_pool", [{"unique_id": "1"}], 0.0, "rx", None
    )


@pytest.mark.asyncio
async def test_holdout_guards_cutpoints_reuse_mismatch_and_pool_sql(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify holdout cutpoint/pipeline validation, reuse mismatch branches, and _pool_prob_source_sql."""
    import fused_engine.api.routers.review_rounds.holdout as ho_mod

    con = temp_project_store.get_duckdb_connection()
    assert ho_mod._norm_holdout_row_counts(None) == {}
    assert ho_mod._pool_prob_source_sql(con, []) is None
    assert ho_mod._pool_prob_source_sql(con, 123) is None

    f1, f2 = tmp_path / "hp1.parquet", tmp_path / "hp2.parquet"
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "c1": [1]}), f1)
    pq.write_table(pa.table({"unique_id_l": ["3"], "unique_id_r": ["4"], "match_weight": [-1.0], "c2": [2]}), f2)
    assert ho_mod._pool_prob_source_sql(con, [str(f1), str(f2)]) is not None

    con.execute("CREATE TABLE src_h (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_h VALUES ('1','A'),('2','A')")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "h", "unique_id_col": "unique_id"}],
            "blocking": ["l.fn = r.fn"],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_a", name="Hum", kind="human"),
                LabelSet(id="ls_z", name="Imp", kind="imported"),
                LabelSet(id="ls_ho_lbl", name="HoWithLbl", kind="holdout"),
            ]
        )
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h_ho", threshold_weight=0.0, applied=True))
        s.flush()
        s.add(
            Label(
                label_set_id="ls_ho_lbl",
                uid_l="1",
                src_l="h",
                uid_r="2",
                src_r="h",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="holdout",
            )
        )
        s.commit()

    # Non-finite / 4-element cutpoints -> 422; blocking without comparisons -> 409; comparisons without blocking -> 409
    assert (
        await client.post("/api/v1/review/holdout-sample", json={"cutpoints": [-4.0, -1.0, 0.0, 4.0]})
    ).status_code == 422
    assert (await client.post("/api/v1/review/holdout-sample", json={"cutpoints": [-4.0, 0.0, 0.0]})).status_code == 422
    assert (await client.post("/api/v1/review/holdout-sample")).status_code == 409

    temp_project_store.update_config(lambda c: c.update({"blocking": [], "comparisons": [_exact("fn")]}))
    assert (await client.post("/api/v1/review/holdout-sample")).status_code == 409

    # _compute_round_oasis_metrics edge cases: NaN threshold, empty/NaN review_pool
    assert ho_mod._compute_round_oasis_metrics(temp_project_store, "v1", float("nan"), "ls_a") is None
    con.execute("CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)")
    assert ho_mod._compute_round_oasis_metrics(temp_project_store, "v1", 0.0, "ls_a") is None
    con.execute("INSERT INTO review_pool VALUES ('1','2','nan'::DOUBLE)")
    assert ho_mod._compute_round_oasis_metrics(temp_project_store, "v1", 0.0, "ls_a") is None

    # Holdout set with existing label (ls_ho_lbl) is NOT reused; a fresh holdout LabelSet is created
    con.execute(
        "CREATE TABLE blocked_pairs (join_key_l VARCHAR, join_key_r VARCHAR); INSERT INTO blocked_pairs VALUES ('h-__-1','h-__-2')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',1.5)"
    )
    temp_project_store.update_config(lambda c: c.update({"blocking": []}))
    r_ho = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 1, "seed": 42})
    assert r_ho.status_code == 200
    assert r_ho.json()["label_set_id"] not in {"ls_a", "ls_z", "ls_ho_lbl"}
    assert r_ho.json()["round"]["labeled_count"] == 0


@pytest.mark.asyncio
async def test_review_rounds_router_list_chain_cursor_and_empty_inputs(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify NO_INPUT_SOURCES, NO_TRAINED_MODEL, label_set 404, model_order_key, list filtering, and cursor no-op."""
    from datetime import UTC, datetime

    import fused_engine.api.routers.review_rounds as rr_mod

    assert (await client.post("/api/v1/review/holdout-sample")).status_code == 409
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_r (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_r VALUES ('1','Ada'),('2','Ada'),('3','Bob'),('4','Bob')"
    )
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO review_pool VALUES ('1','2',1.5), ('3','4',1.2)"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "r", "unique_id_col": "unique_id"}]}
    )

    assert (await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_missing", "sample_size": 1})).json()[
        "code"
    ] == "NO_TRAINED_MODEL"

    t_old = datetime(2025, 1, 1, tzinfo=UTC)
    t_same = datetime(2026, 1, 1, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as s:
        s.add_all([LabelSet(id="ls_a", name="A", kind="human"), LabelSet(id="ls_b", name="B", kind="human")])
        mv0 = ModelVersion(
            version="v1", kind="em", blocking_hash="h", threshold_weight=0.0, applied=False, created_at=t_old
        )
        mv1 = ModelVersion(
            version="v2", kind="em", blocking_hash="h", threshold_weight=0.0, applied=False, created_at=t_same
        )
        mv_cust = ModelVersion(
            version="custom_m", kind="em", blocking_hash="h", threshold_weight=0.0, applied=True, created_at=t_same
        )
        s.add_all([mv0, mv1, mv_cust])
        s.flush()
        assert rr_mod._model_order_key(mv1) > rr_mod._model_order_key(mv_cust)
        s.add_all(
            [
                ReviewRound(
                    id="rr_a1",
                    label_set_id="ls_a",
                    model_in_version="custom_m",
                    status="aborted",
                    record_ids_json=["1:2"],
                ),
                ReviewRound(
                    id="rr_b1",
                    label_set_id="ls_b",
                    model_in_version="custom_m",
                    model_out_version="v1",
                    status="completed",
                    record_ids_json=["1:2"],
                    finished_at=t_same,
                ),
            ]
        )
        s.commit()

    assert (
        await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_missing", "sample_size": 1})
    ).status_code == 404
    listed_b = (await client.get("/api/v1/review/rounds", params={"label_set_id": "ls_b"})).json()
    assert [r["id"] for r in listed_b] == ["rr_b1"]
    assert listed_b[0]["labeled_count"] == 0

    backup_calls: list[int] = []
    monkeypatch.setattr(temp_project_store, "backup_sqlite", lambda: backup_calls.append(1))
    r_same = await client.put("/api/v1/review/rounds/rr_b1/cursor", json={"current_index": 0})
    assert r_same.status_code == 200
    assert backup_calls == []
    r_same_st = await client.put("/api/v1/review/rounds/rr_b1/cursor", json={"current_index": 1, "status": "completed"})
    assert r_same_st.status_code == 200
    assert backup_calls == []
    assert r_same_st.json()["finished_at"] == t_same.isoformat()

    # Chain model resolves non-missing model only when newer than active
    r_new = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_b", "sample_size": 1})
    assert r_new.status_code == 200
    assert r_new.json()["model_in_version"] == "custom_m"


def test_dedup_and_format_batch_pair_id_formatting_and_cap() -> None:
    """Verify dedup_and_format_batch formats asymmetric default/non-default sources and enforces sample_size cap >256 and 0."""
    rows = [
        {"unique_id": "1", "source_dataset": "default", "best_candidate_id": "2", "best_candidate_src": "default"},
        {"unique_id": "1", "source_dataset": "crm", "best_candidate_id": "2", "best_candidate_src": "default"},
        {"unique_id": "1", "source_dataset": "erp", "best_candidate_id": "2", "best_candidate_src": "default"},
        {"unique_id": "1", "source_dataset": "default", "best_candidate_id": "2", "best_candidate_src": "crm"},
        {"unique_id": "1", "source_dataset": "default", "best_candidate_id": "2", "best_candidate_src": "erp"},
    ]
    dedup, ids = dedup_and_format_batch(rows, 10)
    assert len(dedup) == 5
    assert ids == ["1:2", "crm:1:default:2", "erp:1:default:2", "default:1:crm:2", "default:1:erp:2"]

    _, capped_zero = dedup_and_format_batch(rows[:2], 0)
    assert len(capped_zero) == 1

    big_batch = [
        {"unique_id": str(i), "source_dataset": "crm", "best_candidate_id": str(i + 1000), "best_candidate_src": "erp"}
        for i in range(305)
    ]
    cap_n = int("300")
    big_dedup, big_ids = dedup_and_format_batch(big_batch, cap_n)
    assert len(big_dedup) == 300
    assert len(big_ids) == 300


@pytest.mark.asyncio
async def test_round_sampling_seen_sources_anchors_and_colon_uids(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify multi-source seen UIDs (< 'default'), anchor record_ids, and colon known_uids via POST /review/rounds."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_crm (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_crm VALUES ('10','A'),('30','B'),('42','C'),('50','D'); "
        "CREATE TABLE src_erp (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_erp VALUES ('10','A'),('20','E'),('60','F'),('99','G');"
    )
    con.execute(
        "CREATE TABLE review_pool (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO review_pool VALUES "
        "('crm','10','erp','20',0.0,0.5), ('erp','10','crm','30',1.0,0.67), "
        "('crm','42','erp','99',0.1,0.52), ('crm','50','erp','60',2.0,0.8)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "crm", "unique_id_col": "unique_id"}, {"name": "erp", "unique_id_col": "unique_id"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all([LabelSet(id="ls_ms", name="MS", kind="human"), LabelSet(id="ls_ext", name="Ext", kind="imported")])
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h_ms", threshold_weight=0.0, applied=True))
        s.add(
            ReviewRound(
                id="rr_anc",
                label_set_id="ls_ms",
                model_in_version="v1",
                status="completed",
                record_ids_json=["crm:42", "erp:99"],
            )
        )
        s.flush()
        s.add(
            Label(
                id="l_crm10",
                label_set_id="ls_ms",
                src_l="crm",
                uid_l="10",
                src_r="erp",
                uid_r="20",
                clerical_match_score=1.0,
                reviewer="e",
                queue_source="al",
            )
        )
        s.commit()

    r_ms = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_ms", "sample_size": 2})
    assert r_ms.status_code == 200
    body = r_ms.json()
    got_pairs = {frozenset({(p[0], p[1]), (p[2], p[3])}) for p in (x.split(":") for x in body["record_ids"])}
    assert got_pairs == {frozenset({("erp", "10"), ("crm", "30")}), frozenset({("crm", "50"), ("erp", "60")})}
    cand_pq = temp_project_store.project_dir / "review" / f"round_{body['id']}_candidates.parquet"
    anchors = {r[0] for r in con.execute("SELECT anchor_uid FROM read_parquet(?)", [cand_pq.as_posix()]).fetchall()}
    assert {"crm:50", "erp:60"} & anchors


@pytest.mark.asyncio
async def test_round_sampling_colon_known_uids_and_single_source_bare_uid(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify colon-UID known_uids guard (not split into fake pair) and single_source bare-UID exclusion in OASIS."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ent (unique_id VARCHAR); INSERT INTO src_ent VALUES ('urn:1'),('urn'),('1'),('3'),('4'),('5'),('6'),('98'),('99');"
    )
    con.execute(
        "CREATE TABLE review_pool (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO review_pool VALUES ('other','urn','other','1',0.0,0.5), ('other','3','other','4',0.1,0.52), ('other','5','other','6',2.0,0.8)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "ent", "unique_id_col": "unique_id"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_col", name="Colon", kind="human"))
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h_col", threshold_weight=0.0, applied=True))
        s.add(
            ReviewRound(
                id="rr_col1",
                label_set_id="ls_col",
                model_in_version="v1",
                status="completed",
                record_ids_json=["urn:1"],
            )
        )
        s.flush()
        s.add_all(
            [_lbl("lc_def", "ls_col", "3", "99", 0.0, "default"), _lbl("lc_def2", "ls_col", "4", "98", 0.0, "default")]
        )
        s.commit()

    r_oas = await client.post(
        "/api/v1/review/rounds", json={"label_set_id": "ls_col", "sample_size": 2, "sampling_strategy": "oasis"}
    )
    assert r_oas.status_code == 200
    assert set(r_oas.json()["record_ids"]) == {"other:urn:other:1", "other:5:other:6"}


@pytest.mark.asyncio
async def test_round_sampling_cte_topup_oasis_strategy_and_suspicious_routing(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CTE pass-1 seen_uids/dedup/suspicious, pass-2 top-up (5-1=4), and OASIS strategy top-up."""
    import fused_engine.api.routers.review as rev_router
    from fused_engine.review import sample_review_batch_cte as real_cte

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_crm (unique_id VARCHAR); INSERT INTO src_crm VALUES ('1'),('3'),('5'),('7'),('9'); "
        "CREATE TABLE src_erp (unique_id VARCHAR); INSERT INTO src_erp VALUES ('2'),('4'),('6'),('8'),('10'); "
        "CREATE TABLE src_alt (unique_id VARCHAR); INSERT INTO src_alt VALUES ('1');"
    )
    con.execute(
        "CREATE TABLE review_pool (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO review_pool VALUES "
        "('crm','1','erp','2',0.0,0.5), ('alt','1','erp','2',0.05,0.51), "
        "('crm','3','erp','4',0.1,0.52), ('erp','4','crm','3',0.1,0.52), "
        "('crm','5','erp','6',0.2,0.53), ('crm','7','erp','8',0.3,0.55), ('crm','9','erp','10',0.4,0.57)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "crm"}, {"name": "erp"}, {"name": "alt"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_topup", name="TopUp", kind="human"),
                LabelSet(id="ls_topup5", name="TopUp5", kind="human"),
                LabelSet(id="ls_topup_oas", name="TopUpOas", kind="human"),
            ]
        )
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="h_tu",
                threshold_weight=0.0,
                applied=True,
                metrics_json={"suspicious_uids": ["crm:7"]},
            )
        )
        s.flush()
        seen_uid_seed = [
            ("lu1", "alt", "1", "erp", "99"),
            ("lu2", "crm", "3", "erp", "99"),
            ("lu3", "erp", "4", "crm", "99"),
            ("lu4", "crm", "5", "erp", "99"),
            ("lu5", "erp", "6", "crm", "99"),
            ("lu6", "crm", "7", "erp", "99"),
            ("lu7", "erp", "8", "crm", "99"),
            ("lu8", "crm", "9", "erp", "99"),
            ("lu9", "erp", "10", "crm", "99"),
        ]
        s.add_all(
            [
                Label(
                    id=f"{lid}_{ls}",
                    label_set_id=ls,
                    src_l=sl,
                    uid_l=ul,
                    src_r=sr,
                    uid_r=ur,
                    clerical_match_score=0.0,
                    reviewer="e",
                    queue_source="al",
                )
                for ls in ("ls_topup", "ls_topup5", "ls_topup_oas")
                for lid, sl, ul, sr, ur in seen_uid_seed
            ]
        )
        s.commit()

    calls: list[dict[str, Any]] = []

    def _spy_cte(*args: Any, **kw: Any) -> list[dict[str, Any]]:
        calls.append(
            {"batch_size": kw.get("batch_size"), "seen_uids": kw.get("seen_uids"), "susp": kw.get("suspicious_uids")}
        )
        return real_cte(*args, **kw)

    monkeypatch.setattr(rev_router, "sample_review_batch_cte", _spy_cte)

    r_1 = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_topup", "sample_size": 1})
    assert r_1.status_code == 200
    assert r_1.json()["record_ids"] == ["crm:1:erp:2"]
    assert len(calls) == 1
    assert calls[0]["seen_uids"] is not None
    assert calls[0]["susp"] == ["crm:7"]

    calls.clear()
    r_5 = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_topup5", "sample_size": 5})
    assert r_5.status_code == 200
    assert len(r_5.json()["record_ids"]) == 5
    assert len(calls) == 2
    assert calls[1]["batch_size"] == 4
    assert "alt:1:erp:2" in r_5.json()["record_ids"]

    r_oas5 = await client.post(
        "/api/v1/review/rounds", json={"label_set_id": "ls_topup_oas", "sample_size": 5, "sampling_strategy": "oasis"}
    )
    assert r_oas5.status_code == 200
    assert len(r_oas5.json()["record_ids"]) == 5


@pytest.mark.asyncio
async def test_round_sampling_parquet_fallbacks_empty_and_in_memory(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify 0-row parquet skip, union_by_name across mismatched schemas, incremental isolation, self-pair 422, and in-memory guard."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_s (unique_id VARCHAR); INSERT INTO src_s VALUES ('1'),('2'),('3'),('4'),('5'),('6');")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',0.1)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "s"}],
            "active_blocking_hash": "h1",
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all([LabelSet(id="ls_pq", name="PQ", kind="human"), LabelSet(id="ls_pq2", name="PQ2", kind="human")])
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h1", threshold_weight=0.0, applied=True))
        s.commit()

    p_h1 = temp_project_store.pairs_dir / "h1"
    (p_h1 / "pool").mkdir(parents=True, exist_ok=True)
    empty_pool = p_h1 / "pool" / "review_pool_v1.parquet"
    pq.write_table(
        pa.table(
            {
                "unique_id_l": pa.array([], type=pa.string()),
                "unique_id_r": pa.array([], type=pa.string()),
                "match_weight": pa.array([], type=pa.float64()),
            }
        ),
        empty_pool,
    )
    assert (
        await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_pq", "sample_size": 1})
    ).status_code == 200

    empty_pool.unlink()
    (p_h1 / "pool" / "v1").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [0.1]}),
        p_h1 / "pool" / "v1" / "part-0.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["s"],
                "unique_id_l": ["3"],
                "source_dataset_r": ["s"],
                "unique_id_r": ["4"],
                "match_weight": [0.2],
            }
        ),
        p_h1 / "pool" / "v1" / "part-1.parquet",
    )
    (p_h1 / "scored" / "v1").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["5"], "unique_id_r": ["6"], "match_weight": [0.3]}),
        p_h1 / "scored" / "v1" / "aaa.parquet",
    )
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [0.3]}),
        p_h1 / "scored" / "v1" / "incremental_edges.parquet",
    )
    h2_inc = temp_project_store.pairs_dir / "h2" / "scored" / "v1"
    h2_inc.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["5"], "unique_id_r": ["6"], "match_weight": [0.3]}),
        h2_inc / "incremental_edges.parquet",
    )

    r_u = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_pq2", "sample_size": 5})
    assert r_u.status_code == 200
    assert {frozenset(x.split(":")) for x in r_u.json()["record_ids"]} == {
        frozenset({"1", "2"}),
        frozenset({"s", "3", "4"}),
    }
    assert any(x in {"s:3:s:4", "s:4:s:3"} for x in r_u.json()["record_ids"])

    import fused_engine.api.routers.review_rounds.sampling as samp_mod

    (p_h1 / "scored" / "v1" / "incremental_edges.parquet").unlink()
    root_inc = temp_project_store.pairs_dir / "incremental_edges.parquet"
    pq.write_table(pa.table({"unique_id_l": ["5"], "unique_id_r": ["6"], "match_weight": [0.3]}), root_inc)
    assert str(root_inc) in samp_mod._find_incremental_edge_parquets(temp_project_store, "v1", [])

    fb1, fb2 = tmp_path / "m_fb1.parquet", tmp_path / "m_fb2.parquet"
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"]}), fb1)
    pq.write_table(
        pa.table({"source_dataset_l": ["s"], "unique_id_l": ["3"], "source_dataset_r": ["s"], "unique_id_r": ["4"]}),
        fb2,
    )
    assert samp_mod._fallback_raw_parquet_pairs(con, [str(fb1), str(fb2)], None, 5) == ["1:2", "s:3:s:4"]

    with ProjectStore(":memory:", in_memory=True) as mem:
        mem.initialize_layout("MemReview")
        mc = mem.get_duckdb_connection()
        mc.execute(
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','1',0.5)"
        )
        samp_mod._materialize_round_candidates_safe(mc, mem, "scored_pairs", [{"unique_id": "1"}], 0.0, "rx", None)

    for p in (p_h1 / "pool" / "v1").glob("*.parquet"):
        p.unlink()
    (p_h1 / "scored" / "v1" / "aaa.parquet").unlink()
    (h2_inc / "incremental_edges.parquet").unlink()
    root_inc.unlink()
    con.execute("DELETE FROM scored_pairs; INSERT INTO scored_pairs VALUES ('1','1',0.5)")
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO review_pool VALUES ('1','1',0.5)"
    )
    assert (
        await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_pq", "sample_size": 1})
    ).status_code == 422


@pytest.mark.asyncio
async def test_round_label_set_isolation_active_kind_and_uow_retries(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GET /label-sets, label-set kind isolation (active/human/simulation/imported), and retriable_uow retries."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_iso (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_iso VALUES ('1','A'),('2','A'),('3','B'),('4','B'),('5','C'),('6','C'),('7','D'),('8','D'),('9','E'),('10','E')"
    )
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO review_pool VALUES ('1','2',0.1),('3','4',0.2),('5','6',0.3),('7','8',0.4); "
        "CREATE TABLE scored_pairs AS SELECT * FROM review_pool UNION ALL SELECT '9','10',1.5"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "iso"}],
            "comparisons": [_exact("fn")],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_a", name="A", kind="human"),
                LabelSet(id="ls_m", name="M", kind="active"),
                LabelSet(id="ls_retry", name="Retry", kind="human"),
                LabelSet(id="ls_z", name="Z", kind="human"),
                LabelSet(id="ls_sim", name="Sim", kind="simulation"),
                LabelSet(id="ls_imp", name="Imp", kind="imported"),
                ModelVersion(version="v1", kind="em", blocking_hash="h_iso", threshold_weight=0.0, applied=True),
            ]
        )
        s.flush()
        s.add_all(
            [
                _lbl("la", "ls_a", "1", "2", 1.0, "iso"),
                _lbl("lz", "ls_z", "3", "4", 1.0, "iso"),
                _lbl("lsim", "ls_sim", "5", "6", 1.0, "iso"),
                _lbl("limp", "ls_imp", "7", "8", 0.0, "iso"),
            ]
        )
        s.commit()

    ls_resp = await client.get("/api/v1/review/label-sets")
    assert ls_resp.status_code == 200
    assert {"ls_a", "ls_m", "ls_imp"} <= {row["id"] for row in ls_resp.json()}

    r_iso = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_m", "sample_size": 4})
    assert r_iso.status_code == 200
    assert {tuple(sorted(x.split(":"))) for x in r_iso.json()["record_ids"]} == {("1", "2"), ("3", "4"), ("5", "6")}

    orig_session = temp_project_store.get_sqlite_session
    tripped: set[str] = set()

    def _flaky_session(*args: Any, **kwargs: Any) -> Any:
        for fr in traceback.extract_stack(limit=6):
            if (
                fr.name in {"_create", "_read_prior", "_find_or_create_holdout_set_and_round"}
                and fr.name not in tripped
            ):
                tripped.add(fr.name)
                raise OperationalError("SELECT 1", {}, sqlite3.OperationalError("database is locked"))
        return orig_session(*args, **kwargs)

    monkeypatch.setattr(temp_project_store, "get_sqlite_session", _flaky_session)
    assert (
        await client.post("/api/v1/review/label-sets", json={"name": "RetryLS", "kind": "human"})
    ).status_code == 201
    assert (
        await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_retry", "sample_size": 1})
    ).status_code == 200
    assert (await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 1, "seed": 42})).status_code == 200
    assert tripped == {"_create", "_read_prior", "_find_or_create_holdout_set_and_round"}


@pytest.mark.asyncio
async def test_round_chain_order_cursor_transitions_and_holdout_retrain_guard(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify v0 vs non-numeric model chaining, cursor status/finished_at/cache/backup, and holdout retrain guard."""
    from datetime import UTC, datetime

    import fused_engine.api.routers.review_rounds as rr_mod

    t_same = datetime(2026, 2, 1, tzinfo=UTC)
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_ch (unique_id VARCHAR); INSERT INTO src_ch VALUES ('1'),('2'),('3'),('4');")
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO review_pool VALUES ('1','2',0.5),('3','4',0.4)"
    )
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "ch"}]})
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_a", name="A", kind="human"),
                LabelSet(id="ls_b", name="B", kind="human"),
                LabelSet(id="ls_ho", name="HO", kind="holdout"),
            ]
        )
        mv_v0 = ModelVersion(
            version="v0", kind="em", blocking_hash="h", threshold_weight=0.0, applied=False, created_at=t_same
        )
        mv_v2 = ModelVersion(
            version="v2", kind="em", blocking_hash="h", threshold_weight=0.0, applied=False, created_at=t_same
        )
        mv_z = ModelVersion(
            version="z_custom", kind="em", blocking_hash="h", threshold_weight=0.0, applied=True, created_at=t_same
        )
        s.add_all([mv_v0, mv_v2, mv_z])
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_a_done",
                    label_set_id="ls_a",
                    model_in_version="z_custom",
                    model_out_version="v2",
                    status="completed",
                    record_ids_json=["1:2"],
                ),
                ReviewRound(
                    id="rr_b_done",
                    label_set_id="ls_b",
                    model_in_version="z_custom",
                    model_out_version="v0",
                    status="completed",
                    record_ids_json=["1:2"],
                ),
                ReviewRound(
                    id="rr_cur",
                    label_set_id="ls_a",
                    model_in_version="z_custom",
                    status="aborted",
                    record_ids_json=["1:2"],
                ),
                ReviewRound(
                    id="rr_ho_nomd",
                    label_set_id="ls_ho",
                    model_in_version="z_custom",
                    status="in_progress",
                    record_ids_json=["1:2"],
                ),
            ]
        )
        s.commit()

    r_ch = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_b", "sample_size": 1})
    assert r_ch.status_code == 200
    assert r_ch.json()["model_in_version"] == "v0"

    inv_calls: list[str] = []
    bkp_calls: list[int] = []
    monkeypatch.setattr(rr_mod, "invalidate_cache_sync", lambda ns: inv_calls.append(ns))
    monkeypatch.setattr(temp_project_store, "backup_sqlite", lambda: bkp_calls.append(1))
    r_upd = await client.put("/api/v1/review/rounds/rr_cur/cursor", json={"current_index": 1, "status": "completed"})
    assert r_upd.status_code == 200
    upd_body = r_upd.json()
    assert upd_body["status"] == "completed"
    assert upd_body["finished_at"] is not None
    assert upd_body["labeled_count"] == 0
    assert upd_body["label_set_kind"] == "human"
    assert inv_calls == ["charts"]
    assert bkp_calls == [1]

    r_ho_comp = await client.put(
        "/api/v1/review/rounds/rr_ho_nomd/cursor", json={"current_index": 1, "status": "completed"}
    )
    assert (r_ho_comp.status_code, r_ho_comp.json()["code"]) == (409, "HOLDOUT_INCOMPLETE")

    r_ho_rt = await client.post("/api/v1/review/rounds/rr_ho_nomd/retrain")
    assert (r_ho_rt.status_code, r_ho_rt.json()["code"]) == (409, "HOLDOUT_RETRAIN_FORBIDDEN")


@pytest.mark.asyncio
async def test_holdout_sample_reuse_mismatch_force_and_sync_guards(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify holdout cutpoint ordering, sync source fallbacks, reuse mismatch matrix, force_resample, and empty-set reuse."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ho (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_ho VALUES ('1','A'),('2','A'),('3','B'),('4','B')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',1.5),('3','4',-1.5)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "ho"}],
            "blocking": [],
            "comparisons": [_exact("fn")],
            "active_blocking_hash": "bbb",
        }
    )
    bdir = temp_project_store.pairs_dir / "bbb" / "blocked"
    bdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"join_key_l": ["ho-__-1"], "join_key_r": ["ho-__-2"]}), bdir / "part-0.parquet")

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="bbb",
                threshold_weight=0.0,
                applied=True,
                settings_json={
                    "blocking_rules_to_generate_predictions": ["l.fn = r.fn"],
                    "comparisons": [_exact("fn")],
                },
            )
        )
        s.add_all(
            [LabelSet(id="ls_a", name="HumLbl", kind="human"), LabelSet(id="ls_ho_b", name="EmptyHO", kind="holdout")]
        )
        s.flush()
        s.add(_lbl("la1", "ls_a", "1", "2", 1.0, "ho"))
        s.commit()

    assert (await client.post("/api/v1/review/holdout-sample", json={"cutpoints": [2.0, 0.0, 4.0]})).status_code == 422

    # mv.settings_json has blocking_rules -> queued instead of using stale scored_pairs
    queued_jobs: list[str] = []
    import fused_engine.api.routers.review as rev_router

    def _submit_job(**kw: Any) -> str:
        queued_jobs.append(str(kw["kind"]))
        return "job_ho_q"

    monkeypatch.setattr(rev_router.job_manager, "submit_job", _submit_job)
    r_queued = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 1, "seed": 42})
    assert r_queued.status_code == 200
    assert r_queued.json()["status"] == "queued"
    assert r_queued.json()["label_set_id"] == "ls_ho_b"
    assert queued_jobs == ["benchmark"]

    # Now clear mv blocking rules so sync fallback to scored_pairs succeeds despite bfiles existing without sfiles
    with temp_project_store.get_sqlite_session() as s:
        mv = s.get(ModelVersion, "v1")
        assert mv is not None
        mv.settings_json = {"blocking_rules_to_generate_predictions": [], "comparisons": [_exact("fn")]}
        s.add_all(
            [
                ReviewRound(
                    id="rr_m_k1",
                    label_set_id="ls_ho_b",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["1:2"],
                    metrics_delta_json={
                        "kind": "holdout_1band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "n_per_band": 300,
                        "seed": 1000,
                        "blocking_hash": "bbb",
                    },
                ),
                ReviewRound(
                    id="rr_m_k2",
                    label_set_id="ls_ho_b",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["1:2"],
                    metrics_delta_json={
                        "kind": "holdout_other",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "n_per_band": 300,
                        "seed": 1000,
                        "blocking_hash": "bbb",
                    },
                ),
                ReviewRound(
                    id="rr_m_emp",
                    label_set_id="ls_ho_b",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=[],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "n_per_band": 300,
                        "seed": 1000,
                        "blocking_hash": "bbb",
                    },
                ),
                ReviewRound(
                    id="rr_m_c1",
                    label_set_id="ls_ho_b",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["1:2"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-5.0, 0.0, 5.0],
                        "n_per_band": 300,
                        "seed": 1000,
                        "blocking_hash": "bbb",
                    },
                ),
                ReviewRound(
                    id="rr_m_c2",
                    label_set_id="ls_ho_b",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["1:2"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-3.0, 0.0, 3.0],
                        "n_per_band": 300,
                        "seed": 1000,
                        "blocking_hash": "bbb",
                    },
                ),
                ReviewRound(
                    id="rr_m_npb",
                    label_set_id="ls_ho_b",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["1:2"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "n_per_band": 1,
                        "seed": 1000,
                        "blocking_hash": "bbb",
                    },
                ),
                ReviewRound(
                    id="rr_m_seed",
                    label_set_id="ls_ho_b",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["1:2"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "n_per_band": 300,
                        "seed": 2000,
                        "blocking_hash": "bbb",
                    },
                ),
                ReviewRound(
                    id="rr_m_bh",
                    label_set_id="ls_ho_b",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["1:2"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "n_per_band": 300,
                        "seed": 1000,
                        "blocking_hash": "aaa",
                    },
                ),
            ]
        )
        s.commit()

    r_fresh = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 300, "seed": 1000})
    assert r_fresh.status_code == 200
    fresh_id = r_fresh.json()["round_id"]
    assert fresh_id not in {"rr_m_k1", "rr_m_k2", "rr_m_emp", "rr_m_c1", "rr_m_c2", "rr_m_npb", "rr_m_seed", "rr_m_bh"}
    assert r_fresh.json()["round"]["labeled_count"] == 0

    r_reuse = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 300, "seed": 1000})
    assert r_reuse.status_code == 200
    assert r_reuse.json()["round_id"] == fresh_id
    assert r_reuse.json()["round"]["labeled_count"] == 0

    r_force = await client.post(
        "/api/v1/review/holdout-sample", json={"n_per_band": 300, "seed": 1000, "force_resample": True}
    )
    assert r_force.status_code == 200
    assert r_force.json()["round_id"] != fresh_id


@pytest.mark.asyncio
async def test_review_tickets_origins_csp_store_and_holdout_lock(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify TicketStore lifecycle, dev/prod origin validation, CSP nonce/frame-ancestors, truth hiding, and holdout round lock."""
    from fused_engine.api.routers.review_tickets import TicketStore, store_identity

    assert store_identity(None) is None
    with ProjectStore(":memory:", in_memory=True) as mem:
        assert (store_identity(mem) or "").startswith("mem:")

    ts = TicketStore(max_capacity=2)
    t_exp, _ = ts.issue_ticket_with_nonce("r0", ttl_seconds=-1.0, project_key="p1")
    assert ts.validate_and_consume(t_exp, project_key="p1") is None
    t1, _ = ts.issue_ticket_with_nonce("r1", project_key="p1")
    t2, _ = ts.issue_ticket_with_nonce("r2", project_key="p1")
    t3, _ = ts.issue_ticket_with_nonce("r3", project_key="p1")
    assert ts.validate_and_consume(t1, project_key="p1") is None
    assert ts.validate_and_consume(t2, project_key="p2") is None
    assert ts.validate_and_consume(t3, project_key="p2") is None
    t_p2, _ = ts.issue_ticket_with_nonce("r4", project_key="p2")
    t_none, _ = ts.issue_ticket_with_nonce("rn", project_key=None)
    assert ts.validate_and_consume(t_p2, project_key="p3") is None
    assert ts.validate_and_consume(t_none, project_key="p3") is not None
    ts.issue_ticket_with_nonce("r5", project_key="p3")
    assert ts.validate_and_consume(t_p2, project_key="p2") is None

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_t (unique_id VARCHAR, fn VARCHAR, truth_a VARCHAR, top_truth VARCHAR); INSERT INTO src_t VALUES ('1','Ada','c1','c1'),('2','Ada','c1','c1')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',3.0,0.89)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "t", "truth_col": "truth_a"}],
            "truth_col": "top_truth",
            "comparisons": [_exact("fn")],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="ht", applied=True))
        s.add(LabelSet(id="ls_ho_t", name="HOT", kind="holdout"))
        s.add(
            ReviewRound(
                id="rr_ho_t", label_set_id="ls_ho_t", model_in_version="v1", status="completed", record_ids_json=["1:2"]
            )
        )
        s.commit()

    assert (await client.get("/api/v1/review/tool-ticket", params={"model_version": "missing_mv"})).status_code == 404
    assert (
        await client.get("/api/v1/review/tool-ticket", headers={"Origin": "http://evil.example"})
    ).status_code == 403

    monkeypatch.setenv("FUSE_DEV_MODE", "1")
    monkeypatch.setenv("FUSED_FRONTEND_PORT", "99999")
    assert (
        await client.get("/api/v1/review/tool-ticket", headers={"Origin": "http://127.0.0.1:99999"})
    ).status_code == 403

    monkeypatch.setenv("FUSED_FRONTEND_PORT", "4173")
    r_tk = await client.get(
        "/api/v1/review/tool-ticket",
        params={"record_id": "1:2", "round_id": "rr_ho_t", "scores_visible": True},
        headers={"Origin": "HTTP://127.0.0.1:4173/"},
    )
    assert r_tk.status_code == 200
    tk = r_tk.json()
    pg = await client.get(tk["url"], params={"scores_visible": False})
    assert pg.status_code == 200
    assert pg.headers["cache-control"] == "no-store"
    assert f"nonce-{tk['nonce']}" in pg.headers["content-security-policy"]
    assert "http://127.0.0.1:4173" in pg.headers["content-security-policy"]
    assert "const FUSE_HOLDOUT_LOCKED = true;" in pg.text
    assert "truth_a" not in pg.text
    assert "top_truth" not in pg.text
    assert (await client.get(tk["url"])).status_code == 401


@pytest.mark.asyncio
async def test_review_tickets_candidates_parquet_and_bridge_hydration(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify exact round candidate parquet lookup (anchor_uid & no match_weight), multi-source hydration, and bridge unknown-prefix fallback."""
    from fused_engine.storage.models import BridgeResolution

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_crm (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_crm VALUES ('1','Ada'),('2','Ada');"
    )
    con.execute("CREATE TABLE src_erp (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_erp VALUES ('3','Bob');")
    con.execute(
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); INSERT INTO clusters_v1 VALUES ('c9','unk:99',NULL),('c9','crm:1',NULL);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "crm"}, {"name": "erp"}],
            "comparisons": [_exact("fn")],
        }
    )
    rdir = temp_project_store.project_dir / "review"
    rdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "anchor_uid": ["crm:1"],
                "source_dataset_l": ["crm"],
                "unique_id_l": ["1"],
                "source_dataset_r": ["crm"],
                "unique_id_r": ["2"],
            }
        ),
        rdir / "round_rr_cand_candidates.parquet",
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="hc", applied=True))
        s.add(LabelSet(id="ls_c", name="C", kind="human"))
        s.add(Job(id="j_br", kind="incremental", status="completed"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_cand",
                label_set_id="ls_c",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=["crm:1:crm:2"],
            )
        )
        s.add(
            BridgeResolution(
                id="br_1",
                incremental_job_id="j_br",
                uid="3",
                src="erp",
                candidate_cluster_ids_json=["c9"],
                status="pending",
            )
        )
        s.commit()

    tk_anc = (
        await client.get("/api/v1/review/tool-ticket", params={"record_id": "crm:1", "round_id": "rr_cand"})
    ).json()
    pg_anc = await client.get(tk_anc["url"])
    assert pg_anc.status_code == 200
    assert "Ada" in pg_anc.text

    tk_bare = (await client.get("/api/v1/review/tool-ticket", params={"record_id": "1", "round_id": "rr_cand"})).json()
    pg_bare = await client.get(tk_bare["url"])
    assert pg_bare.status_code == 200
    assert "Ada" in pg_bare.text

    tk_br = (
        await client.get("/api/v1/review/tool-ticket", params={"queue_source": "bridge", "bridge_id": "br_1"})
    ).json()
    pg_br = await client.get(tk_br["url"])
    assert pg_br.status_code == 200
    assert "unk:99" in pg_br.text

    tk_empty = (await client.get("/api/v1/review/tool-ticket", params={"record_id": "missing_rec"})).json()
    pg_empty = await client.get(tk_empty["url"])
    assert pg_empty.status_code == 200
    assert "FUSE Labelling Tool" in pg_empty.text
    assert "Ada" not in pg_empty.text
