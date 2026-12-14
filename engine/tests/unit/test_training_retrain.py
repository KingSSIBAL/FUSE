"""Unit tests for active-learning round retraining, pool rescoring, link_type resolution, and threshold shrinkage."""

from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
from sqlalchemy import select, text

import fused_engine.training as tr_mod
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.context import JobCancelledException, JobContext
from fused_engine.splink_layer import training as splink_training
from fused_engine.splink_layer.predict import score_pool_pairs
from fused_engine.storage.models import Job, Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Callable, Generator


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
    st: ProjectStore, jid: str, kind: str, p: dict[str, Any], fn: Callable[[JobContext], None] | None = None
) -> JobContext:
    with st.get_sqlite_session() as s:
        s.add(Job(id=jid, kind=kind, status="running", params_json=p))
        s.commit()
    ctx = JobContext(job_id=jid, kind=kind, params=p, store=st, cancel_flag=threading.Event())
    (fn or tr_mod.run_training_job)(ctx)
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


def _raiser(exc: BaseException) -> Callable[..., Any]:
    def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise exc

    return _raise


def _assert_levels_clamped(levels: list[dict[str, Any]]) -> None:
    for lv in levels:
        if not lv.get("is_null_level"):
            assert 1e-6 <= lv["m_probability"] <= 1.0 - 1e-6
            assert 1e-6 <= lv["u_probability"] <= 1.0 - 1e-6


def test_retrain_uid_cast_pool_flips_snapshot_race_clamp_and_seed(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact active UID type check, scoped pool flips outside SQLite tx, always-clamping, and seed persistence."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE rp_str (unique_id VARCHAR, id INTEGER, fn VARCHAR, sn VARCHAR); INSERT INTO rp_str VALUES ('rec_1', 1, 'Alice', 'Smith'), ('rec_2', 2, 'Alice', 'Smith'), ('rec_3', 3, 'Bob', 'Jones');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "rp_str"}],
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
            "seed": 777,
        }
    )

    unclamped = {
        "link_type": "dedupe_only",
        "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
        "comparisons": [
            {
                "output_column_name": "sn",
                "comparison_levels": [
                    {"sql_condition": '"sn_l" IS NULL OR "sn_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"sn_l" = "sn_r"', "m_probability": 1.0 - 1e-12, "u_probability": 1e-12},
                    {"sql_condition": "ELSE", "m_probability": 1e-12, "u_probability": 1.0 - 1e-12},
                ],
            }
        ],
    }
    with t_store.get_sqlite_session() as s:
        mv1 = tr_mod.save_model_version(
            s, t_store, unclamped, {"kind": "em", "seed": 777, "blocking_hash": "hash_active", "applied": True}
        )
        assert mv1.seed == 777
        s.add_all(
            [
                LabelSet(id="ls_neg", name="NegOnly", kind="human"),
                ReviewRound(
                    id="rnd_race",
                    label_set_id="ls_neg",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["rec_1:rec_2"],
                ),
            ]
        )
        s.flush()
        s.add(_lbl("ln1", "ls_neg", "rec_1", "rec_2", 0.0, "rp_str"))
        s.commit()
    t_store.write_config({**t_store.read_config(), "active_blocking_hash": "hash_active"})

    stale_dir = t_store.pairs_dir / "hash_stale" / "pool"
    active_dir = t_store.pairs_dir / "hash_active" / "pool"
    stale_dir.mkdir(parents=True, exist_ok=True)
    active_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"pair_id": pa.array([1], type=pa.uint64()), "match_weight": [1.0]}),
        stale_dir / "review_pool_v1.parquet",
    )
    pq.write_table(
        pa.table({"pair_id": pa.array([1], type=pa.uint64()), "match_weight": [-1.0]}),
        stale_dir / "review_pool_v2.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "unique_id_l": ["rec_1"],
                "unique_id_r": ["rec_2"],
                "match_weight": [1.0],
                "pair_id": pa.array([1], type=pa.uint64()),
            }
        ),
        active_dir / "review_pool_v1.parquet",
    )

    def _fail_pool(*_a: Any, **_kw: Any) -> Any:
        with t_store.get_sqlite_session() as cs:
            cs.add(LabelSet(id="ls_concurrent", name="Concurrent", kind="human"))
            cs.commit()
        raise RuntimeError("boom")

    monkeypatch.setattr(tr_mod, "score_pool_pairs", _fail_pool)
    _run_job(
        t_store,
        "j_neg",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_neg", "round_id": "rnd_race"},
        tr_mod.run_retrain_round_job,
    )

    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        rnd = s.get(ReviewRound, "rnd_race")
        assert mv2 is not None
        assert mv2.seed == 777
        _assert_levels_clamped(mv2.settings_json["comparisons"][0]["comparison_levels"])
        assert rnd is not None
        assert rnd.status == "completed"
        assert rnd.model_out_version == "v2"
        assert rnd.pool_pair_flips is None
        assert rnd.pool_flip_rate is None

    tbl_name = tr_mod._register_labels_table(
        con,
        {"rp_str": "rp_str"},
        t_store.read_config(),
        None,
        "ls_neg",
        [
            {
                "unique_id_l": "rec_1",
                "source_dataset_l": "rp_str",
                "unique_id_r": "rec_2",
                "source_dataset_r": "rp_str",
                "clerical_match_score": 0.0,
            }
        ],
    )
    try:
        assert con.execute(f'SELECT unique_id_l, unique_id_r FROM "{tbl_name}"').fetchall() == [("rec_1", "rec_2")]
    finally:
        con.execute(f'DROP TABLE IF EXISTS "{tbl_name}"')


@pytest.mark.parametrize("link_mode", ["link_only", "link_and_dedupe"])
def test_retrain_round_dedupe_parent_on_multisource_uses_cfg_link_mode(t_store: ProjectStore, link_mode: str) -> None:
    """Verify run_retrain_round_job overrides a dedupe_only parent link_type from cfg when 2+ sources are active."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_left (unique_id INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_left VALUES (1, 'Alice', 'Smith'), (2, 'Bob', 'Jones'); "
        "CREATE TABLE src_right (unique_id INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_right VALUES (1, 'Alice', 'Smith'), (2, 'Alicia', 'Smith'), (3, 'Bob', 'Jones');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "left"}, {"name": "right"}],
            "link_mode": link_mode,
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
            "seed": 42,
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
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
        s.add(LabelSet(id="ls_ms_lt", name="MultiSourceLinkType", kind="human"))
        s.flush()
        s.add_all(
            [
                Label(
                    id="lms1",
                    label_set_id="ls_ms_lt",
                    uid_l="1",
                    uid_r="1",
                    src_l="left",
                    src_r="right",
                    clerical_match_score=1.0,
                    reviewer="e",
                    queue_source="al",
                ),
                Label(
                    id="lms2",
                    label_set_id="ls_ms_lt",
                    uid_l="1",
                    uid_r="2",
                    src_l="left",
                    src_r="right",
                    clerical_match_score=0.0,
                    reviewer="e",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

    _run_job(
        t_store,
        f"j_rt_{link_mode}",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_ms_lt"},
        tr_mod.run_retrain_round_job,
    )

    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        assert mv2.settings_json["link_type"] == link_mode


def test_retrain_round_link_only_parent_on_single_source_resolves_dedupe_only(t_store: ProjectStore) -> None:
    """Verify run_retrain_round_job resolves link_type='dedupe_only' when a link_only parent is retrained on 1 source."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_only (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_only VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Smith'), (3, 'Bob', 'Jones')"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "only"}],
            "link_mode": "link_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
            "seed": 42,
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                applied=True,
                threshold_weight=0.0,
                settings_json={
                    "link_type": "link_only",
                    "unique_id_column_name": "unique_id",
                    "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
                    "comparisons": [_exact("sn"), _exact("fn")],
                },
            )
        )
        s.add(LabelSet(id="ls_1s_lt", name="SingleSourceLinkType", kind="human"))
        s.flush()
        s.add_all([_lbl("l1s1", "ls_1s_lt", "1", "2", 1.0, "only"), _lbl("l1s2", "ls_1s_lt", "1", "3", 0.0, "only")])
        s.commit()

    _run_job(
        t_store,
        "j_rt_1s",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_1s_lt"},
        tr_mod.run_retrain_round_job,
    )

    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        assert mv2.settings_json["link_type"] == "dedupe_only"


def test_update_round_on_retrain_respects_prev_pool_link_type(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _update_round_on_retrain skips rescoring when prev pool link_type mismatches and writes nxt sidecar only when prev sidecar matched."""
    bhash = "bhash_lt_guard"
    t_store.write_config({**t_store.read_config(), "active_blocking_hash": bhash})
    pdir = t_store.pairs_dir / bhash / "pool"
    pdir.mkdir(parents=True, exist_ok=True)
    prev = pdir / "review_pool_v1.parquet"
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [-1.0]}), prev)
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1", kind="em", blocking_hash=bhash, applied=True, settings_json={"link_type": "link_only"}
                ),
                ModelVersion(
                    version="v2",
                    parent_version="v1",
                    kind="labels",
                    blocking_hash=bhash,
                    applied=False,
                    settings_json={"link_type": "link_and_dedupe"},
                ),
                ModelVersion(
                    version="v3",
                    parent_version="v1",
                    kind="labels",
                    blocking_hash=bhash,
                    applied=False,
                    settings_json={"link_type": "link_only"},
                ),
                LabelSet(id="ls_lt", name="LT", kind="human"),
                ReviewRound(id="rnd_lt", label_set_id="ls_lt", model_in_version="v1", status="in_progress"),
            ]
        )
        s.commit()

    calls: list[Path] = []

    def _mock_score_pool(_lnk: Any, _p: Any, nxt: Path, **_kw: Any) -> None:
        calls.append(nxt)
        pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [2.0]}), nxt)

    flip_kwargs: list[dict[str, Any]] = []

    def _spy_flip(*_a: Any, **kw: Any) -> tuple[int, float]:
        flip_kwargs.append(kw)
        return (1, 1.0)

    monkeypatch.setattr(tr_mod, "score_pool_pairs", _mock_score_pool)
    monkeypatch.setattr(tr_mod, "compute_pool_flip_rate", _spy_flip)
    con = t_store.get_duckdb_connection()
    lnk_ld = SimpleNamespace(_settings_obj=SimpleNamespace(_link_type="link_and_dedupe"))
    lnk_lo = SimpleNamespace(_settings_obj=SimpleNamespace(_link_type="link_only"))

    prev.with_suffix(".link_type").write_text("link_only|777", encoding="utf-8")
    tr_mod._update_round_on_retrain(con, t_store, lnk_ld, "rnd_lt", "v2", 0.0)
    assert calls == []
    assert not (pdir / "review_pool_v2.parquet").exists()
    assert not (pdir / "review_pool_v2.link_type").exists()

    prev.with_suffix(".link_type").unlink()
    tr_mod._update_round_on_retrain(con, t_store, lnk_ld, "rnd_lt", "v2", 0.0)
    assert calls == []
    assert not (pdir / "review_pool_v2.parquet").exists()

    tr_mod._update_round_on_retrain(con, t_store, lnk_lo, "rnd_lt", "v2", 0.0)
    assert len(calls) == 1
    assert (pdir / "review_pool_v2.parquet").is_file()
    assert not (pdir / "review_pool_v2.link_type").exists()

    t_store.write_config({**t_store.read_config(), "seed": 777})
    prev.with_suffix(".link_type").write_text("link_only|777", encoding="utf-8")
    tr_mod._update_round_on_retrain(con, t_store, lnk_lo, "rnd_lt", "v3", 1.5, prev_thr=0.5, seed=777)
    assert len(calls) == 2
    from fused_engine.predict.pool import read_pool_link_type

    assert read_pool_link_type(pdir / "review_pool_v3.parquet") == ("link_only", 777)
    assert not (pdir / "review_pool_v3.link_type").exists()
    assert flip_kwargs[-1]["threshold_weight"] == pytest.approx(1.5)
    assert flip_kwargs[-1]["prev_threshold_weight"] == pytest.approx(0.5)


def test_em_sessions_propagate_cancellation_and_interrupts(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify single-rule and multi-rule _run_em_sessions re-raise JobCancelledException, InterruptException, and cancel_flag errors."""
    for err_cls in (JobCancelledException, duckdb.InterruptException):
        monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _raiser(err_cls("stop")))
        ctx_c1 = JobContext("j_em_c1", "train_em", {}, t_store, threading.Event())
        with pytest.raises(err_cls, match="stop"):
            tr_mod._run_em_sessions(ctx_c1, SimpleNamespace(), ["l.fn = r.fn"], 1, 100, {})

    seen_rules: list[str] = []

    def _second_rule_interrupt(_lnk: Any, **kw: Any) -> None:
        seen_rules.append(kw["training_rule"])
        if len(seen_rules) == 2:
            raise duckdb.InterruptException("interrupted on rule 2")

    monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _second_rule_interrupt)
    monkeypatch.setattr(splink_training, "clamp_linker_probabilities", lambda _lnk: None)
    ctx_c2 = JobContext("j_em_c2", "train_em", {}, t_store, threading.Event())
    with pytest.raises(duckdb.InterruptException, match="interrupted on rule 2"):
        tr_mod._run_em_sessions(ctx_c2, SimpleNamespace(), ["l.fn = r.fn", "l.sn = r.sn"], 2, 100, {})
    assert seen_rules == ["l.fn = r.fn", "l.sn = r.sn"]

    ev = threading.Event()

    def _cancel_and_fail(*_a: Any, **_kw: Any) -> None:
        ev.set()
        raise RuntimeError("aborted by cancel")

    monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _cancel_and_fail)
    ctx_c3 = JobContext("j_em_c3", "train_em", {}, t_store, ev)
    with pytest.raises(RuntimeError, match="aborted by cancel"):
        tr_mod._run_em_sessions(ctx_c3, SimpleNamespace(), ["l.fn = r.fn"], 1, 100, {})


def test_round_retrain_propagates_cancellation_and_logs_pool_errors(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify _update_round_on_retrain re-raises cancellation without completing ReviewRound and logs warning on non-cancellation error."""
    bhash = "bhash_pool_cancel"
    t_store.write_config({**t_store.read_config(), "active_blocking_hash": bhash})
    pdir = t_store.pairs_dir / bhash / "pool"
    pdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [-1.0]}), pdir / "review_pool_v1.parquet"
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash=bhash,
                    applied=True,
                    settings_json={"link_type": "dedupe_only"},
                ),
                ModelVersion(
                    version="v2",
                    parent_version="v1",
                    kind="labels",
                    blocking_hash=bhash,
                    applied=False,
                    settings_json={"link_type": "dedupe_only"},
                ),
                LabelSet(id="ls_pc", name="PC", kind="human"),
                ReviewRound(id="rnd_pc", label_set_id="ls_pc", model_in_version="v1", status="in_progress"),
            ]
        )
        s.commit()

    con = t_store.get_duckdb_connection()
    lnk = SimpleNamespace(_settings_obj=SimpleNamespace(_link_type="dedupe_only"))
    for err_cls in (JobCancelledException, duckdb.InterruptException):
        monkeypatch.setattr(tr_mod, "score_pool_pairs", _raiser(err_cls("pool cancelled")))
        with pytest.raises(err_cls, match="pool cancelled"):
            tr_mod._update_round_on_retrain(con, t_store, lnk, "rnd_pc", "v2", 0.0)
        with t_store.get_sqlite_session() as s:
            r_chk = s.get(ReviewRound, "rnd_pc")
            assert r_chk is not None
            assert r_chk.status == "in_progress"

    monkeypatch.setattr(tr_mod, "score_pool_pairs", _raiser(OSError("disk I/O error")))
    with caplog.at_level(logging.WARNING, logger="fused_engine.training"):
        tr_mod._update_round_on_retrain(con, t_store, lnk, "rnd_pc", "v2", 0.0)
    assert any("disk I/O error" in rec.message for rec in caplog.records)
    with t_store.get_sqlite_session() as s:
        r_done = s.get(ReviewRound, "rnd_pc")
        assert r_done is not None
        assert r_done.status == "completed"
        assert r_done.pool_pair_flips is None
        assert r_done.pool_flip_rate is None


def test_retrain_round_cancel_during_pool_rescore_resumes_without_duplicate_model(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cancelling run_retrain_round_job during score_pool_pairs checkpoints mv.version and resumes without inserting a duplicate ModelVersion."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE rp (unique_id VARCHAR, fn VARCHAR, sn VARCHAR); INSERT INTO rp VALUES ('1','Alice','Smith'),('2','Alice','Smith'),('3','Bob','Jones'),('4','Cara','Jones');"
    )
    bhash = "bh_resume_pool"
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "rp"}],
            "active_blocking_hash": bhash,
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )
    pdir = t_store.pairs_dir / bhash / "pool"
    pdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [-1.0]}), pdir / "review_pool_v1.parquet"
    )

    v1_settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
        "comparisons": [_exact("sn"), _exact("fn")],
    }
    params = {"kind": "retrain_round", "label_set_id": "ls_res", "round_id": "rnd_res"}
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash=bhash,
                    applied=True,
                    threshold_weight=0.0,
                    settings_json=v1_settings,
                ),
                LabelSet(id="ls_res", name="ResumeLS", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                _lbl("l_res_1", "ls_res", "1", "2", 1.0),
                _lbl("l_res_2", "ls_res", "3", "4", 0.0),
                ReviewRound(id="rnd_res", label_set_id="ls_res", model_in_version="v1", status="in_progress"),
                Job(id="j_rt_res", kind="retrain_round", status="running", params_json=params),
            ]
        )
        s.commit()

    orig_score = score_pool_pairs
    monkeypatch.setattr(tr_mod, "score_pool_pairs", _raiser(JobCancelledException("cancelled in pool rescore")))
    ctx1 = JobContext("j_rt_res", "retrain_round", params, t_store, threading.Event())
    with pytest.raises(JobCancelledException, match="cancelled in pool rescore"):
        tr_mod.run_retrain_round_job(ctx1)

    assert ctx1.is_checkpoint_done("save_model", "0")
    with t_store.get_sqlite_session() as s:
        assert [m.version for m in s.scalars(select(ModelVersion).order_by(ModelVersion.version)).all()] == ["v1", "v2"]
        r_mid = s.get(ReviewRound, "rnd_res")
        assert r_mid is not None
        assert r_mid.status == "in_progress"

    monkeypatch.setattr(tr_mod, "score_pool_pairs", orig_score)
    ctx2 = JobContext("j_rt_res", "retrain_round", params, t_store, threading.Event())
    tr_mod.run_retrain_round_job(ctx2)

    with t_store.get_sqlite_session() as s:
        assert [m.version for m in s.scalars(select(ModelVersion).order_by(ModelVersion.version)).all()] == ["v1", "v2"]
        r_end = s.get(ReviewRound, "rnd_res")
        assert r_end is not None
        assert r_end.status == "completed"
        assert r_end.model_out_version == "v2"
    assert (pdir / "review_pool_v2.parquet").is_file()


def test_training_and_retrain_in_memory_store_uses_temp_dir() -> None:
    """Verify run_training_job and run_retrain_round_job resolve a real temp dir for ProjectStore(':memory:')."""
    st = ProjectStore(":memory:")
    st.initialize_layout("InMemoryTrain")
    try:
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_rp (unique_id BIGINT, fn VARCHAR, sn VARCHAR); INSERT INTO norm_rp VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Smith'), (3, 'Bob', 'Jones'), (4, 'Bob', 'Brown');"
        )
        st.write_config({"blocking": ["l.fn = r.fn"], "comparisons": [_exact("fn"), _exact("sn")]})
        mem_dir = Path(":memory:")
        had_mem_dir = mem_dir.exists()

        _run_job(st, "j_mem_tr", "train_em", {"kind": "em"}, tr_mod.run_training_job)
        with st.get_sqlite_session() as s:
            s.add(LabelSet(id="ls_mem", name="MemLabels", kind="human"))
            s.flush()
            s.add_all([_lbl("l1", "ls_mem", "1", "2", 1.0), _lbl("l2", "ls_mem", "1", "3", 0.0)])
            s.commit()
        _run_job(st, "j_mem_rt", "retrain_round", {"label_set_id": "ls_mem"}, tr_mod.run_retrain_round_job)

        if not had_mem_dir:
            assert not mem_dir.exists()
        base_dir = getattr(st, "_in_memory_base_dir", None)
        assert isinstance(base_dir, Path)
        assert (base_dir / "temp").is_dir()
        with st.get_sqlite_session() as s:
            assert [m.version for m in s.scalars(select(ModelVersion).order_by(ModelVersion.version)).all()] == [
                "v1",
                "v2",
            ]
    finally:
        st.close()
        if isinstance(bd := getattr(st, "_in_memory_base_dir", None), Path) and bd.exists():
            shutil.rmtree(bd, ignore_errors=True)


def test_retrain_null_yaml_blocking_list_does_not_raise_type_error(t_store: ProjectStore) -> None:
    """Verify _retrain_blocking_rules and run_retrain_round_job fallback tolerate blocking: null in project.yaml."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE norm_rp (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_rp VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones');"
    )
    assert tr_mod._retrain_blocking_rules(
        con,
        {"rp": "norm_rp"},
        {"blocking": None},
        {"blocking_rules_to_generate_predictions": ["l.surname = r.surname"]},
    ) == ["l.surname = r.surname"]

    t_store.write_config({"blocking": None, "comparisons": [_exact("surname")]})
    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_null_blk", name="NullBlk", kind="human"))
        s.flush()
        s.add_all([_lbl("ln1", "ls_null_blk", "1", "2", 1.0), _lbl("ln2", "ls_null_blk", "1", "3", 0.0)])
        s.commit()
    _run_job(t_store, "j_null_blk", "retrain_round", {"label_set_id": "ls_null_blk"}, tr_mod.run_retrain_round_job)
    with t_store.get_sqlite_session() as s:
        mv = s.scalar(select(ModelVersion))
        assert mv is not None
        assert mv.blocking_hash == "initial"


def test_retrain_round_pre_cancel_and_missing_or_empty_label_set_errors(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_retrain_round_job checks cancellation before _load_retrain_state and raises 404/422 for missing/empty label sets."""
    cancel_flag = threading.Event()
    cancel_flag.set()
    monkeypatch.setattr(
        tr_mod, "_load_retrain_state", _raiser(AssertionError("_load_retrain_state must not run when pre-cancelled"))
    )
    ctx_cancelled = JobContext("j_rt_pre_cancel", "retrain_round", {"label_set_id": "missing_ls"}, t_store, cancel_flag)
    with pytest.raises(JobCancelledException):
        tr_mod.run_retrain_round_job(ctx_cancelled)
    monkeypatch.undo()

    ctx_404 = JobContext("j_rt_404", "retrain_round", {"label_set_id": "missing_ls"}, t_store, threading.Event())
    with pytest.raises(FuseProblemError) as exc_404:
        tr_mod.run_retrain_round_job(ctx_404)
    assert exc_404.value.status_code == 404
    assert exc_404.value.code == "LABEL_SET_NOT_FOUND"

    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_empty", name="EmptyLS", kind="human"))
        s.commit()

    ctx_422 = JobContext("j_rt_422", "retrain_round", {"label_set_id": "ls_empty"}, t_store, threading.Event())
    with pytest.raises(FuseProblemError) as exc_422:
        tr_mod.run_retrain_round_job(ctx_422)
    assert exc_422.value.status_code == 422
    assert exc_422.value.code == "EMPTY_LABEL_SET"


def test_pool_flip_error_em_prop_floor_and_missing_parent_rollback(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify _rescore_round_pool flip-rate errors, _run_em_sessions 10-row floor, and missing parent rollback."""
    con = t_store.get_duckdb_connection()
    prev = tmp_path / "pool_v1.parquet"
    nxt = tmp_path / "pool_v2.parquet"
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [0.5]}), prev)
    monkeypatch.setattr(tr_mod, "score_pool_pairs", lambda _lnk, src, dst, **_kw: shutil.copyfile(src, dst))
    for err_cls in (JobCancelledException, duckdb.InterruptException):
        monkeypatch.setattr(tr_mod, "compute_pool_flip_rate", _raiser(err_cls("flip stop")))
        with pytest.raises(err_cls, match="flip stop"):
            tr_mod._rescore_round_pool(con, SimpleNamespace(), prev, nxt, "rnd_flip", None, False, 0.0)

    monkeypatch.setattr(tr_mod, "compute_pool_flip_rate", _raiser(RuntimeError("flip boom")))
    with caplog.at_level(logging.WARNING, logger="fused_engine.training"):
        res_flip = tr_mod._rescore_round_pool(con, SimpleNamespace(), prev, nxt, "rnd_flip", None, False, 0.0)
    assert res_flip == (None, None)
    assert any("Failed computing pool flip rate for round rnd_flip: flip boom" in rec.message for rec in caplog.records)

    seen_props: list[float] = []
    monkeypatch.setattr(splink_training, "clamp_linker_probabilities", lambda _lnk: None)
    monkeypatch.setattr(
        tr_mod,
        "estimate_parameters_using_expectation_maximisation",
        lambda _lnk, **kw: seen_props.append(float(kw["record_sample_proportion"])),
    )
    tr_mod._run_em_sessions(
        JobContext("j_floor_50", "train_em", {}, t_store, threading.Event()),
        SimpleNamespace(),
        ["l.fn = r.fn"],
        1,
        50,
        {"record_sample_proportion": 0.05},
    )
    tr_mod._run_em_sessions(
        JobContext("j_floor_5", "train_em", {}, t_store, threading.Event()),
        SimpleNamespace(),
        ["l.fn = r.fn"],
        1,
        5,
        {"record_sample_proportion": 0.1},
    )
    assert seen_props == [pytest.approx(0.2), pytest.approx(1.0)]

    with t_store.get_sqlite_session() as s:
        s.commit()
        s.execute(text("PRAGMA foreign_keys = OFF"))
        s.add(
            ModelVersion(
                version="v_orphan",
                parent_version="v_missing",
                kind="labels",
                applied=True,
                settings_json={"link_type": "dedupe_only"},
            )
        )
        s.commit()
        s.execute(text("PRAGMA foreign_keys = ON"))
        with pytest.raises(tr_mod.ModelVersionNotFoundError, match="v_missing"):
            tr_mod.rollback_model_version(s, t_store, target_version=None)


def test_retrain_round_threshold_shrinkage_and_all_positive_guard(t_store: ProjectStore) -> None:
    """Verify run_retrain_round_job keeps parent_thr when neg_cnt < 2 and shrinks threshold drift on 10 labels."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE shr_src (unique_id INT, fn VARCHAR); INSERT INTO shr_src VALUES (1,'ada'),(2,'ada'),(3,'ada'),(4,'ada'),(5,'bob'),(6,'cam'),(7,'dan'),(8,'eli'),(9,'fay'),(10,'gus');"
    )
    comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True, "label_for_charts": "Null"},
            {
                "sql_condition": '"fn_l" = "fn_r"',
                "label_for_charts": "Exact",
                "m_probability": 0.9,
                "u_probability": 0.1,
            },
            {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    s_json = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.2,
        "comparisons": [comp],
        "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
    }
    t_store.write_config(
        {**t_store.read_config(), "sources": [{"name": "shr_src"}], "link_mode": "dedupe_only", "comparisons": [comp]}
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="h_shr",
                    applied=True,
                    threshold_weight=3.0,
                    settings_json=s_json,
                ),
                LabelSet(id="ls_pos", name="PosOnly", kind="human"),
                LabelSet(id="ls_ten", name="TenLbl", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    label_set_id="ls_pos",
                    uid_l="1",
                    src_l="shr_src",
                    uid_r="2",
                    src_r="shr_src",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="human",
                ),
                Label(
                    label_set_id="ls_pos",
                    uid_l="3",
                    src_l="shr_src",
                    uid_r="4",
                    src_r="shr_src",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="human",
                ),
            ]
        )
        ten_pairs = [
            (1, 2, 1.0),
            (1, 3, 1.0),
            (2, 3, 1.0),
            (3, 4, 1.0),
            (1, 5, 0.0),
            (2, 6, 0.0),
            (3, 7, 0.0),
            (4, 8, 0.0),
            (5, 9, 0.0),
            (6, 10, 0.0),
        ]
        s.add_all(
            [
                Label(
                    label_set_id="ls_ten",
                    uid_l=str(a),
                    src_l="shr_src",
                    uid_r=str(b),
                    src_r="shr_src",
                    clerical_match_score=sc,
                    reviewer="u",
                    queue_source="human",
                )
                for a, b, sc in ten_pairs
            ]
        )
        s.commit()

    _run_job(t_store, "j_pos_only", "train_retrain_round", {"label_set_id": "ls_pos"}, tr_mod.run_retrain_round_job)
    with t_store.get_sqlite_session() as s:
        mv_pos = s.scalar(select(ModelVersion).where(ModelVersion.version == "v2"))
        assert mv_pos is not None
        assert mv_pos.threshold_weight == pytest.approx(3.0)

    _run_job(t_store, "j_ten_shr", "train_retrain_round", {"label_set_id": "ls_ten"}, tr_mod.run_retrain_round_job)
    with t_store.get_sqlite_session() as s:
        mv_ten = s.scalar(select(ModelVersion).where(ModelVersion.version == "v3"))
        assert mv_ten is not None
        assert mv_ten.threshold_weight is not None
        assert -5.0 <= mv_ten.threshold_weight <= 1.3
        assert mv_ten.metrics_json["f1"] == pytest.approx(1.0)
        assert "baseline_f1" in (mv_ten.metrics_json or {})


def _seed_bayes_store(proj_dir: Path, comp: dict[str, Any], s_json: dict[str, Any]) -> ProjectStore:
    st = ProjectStore(proj_dir)
    st.initialize_layout("BayesProj")
    con = st.get_duckdb_connection()
    con.execute(
        "CREATE TABLE mr_src (unique_id INT, fn VARCHAR); INSERT INTO mr_src VALUES (1,'ada'),(2,'ada'),(3,'bob'),(4,'cam'),(5,'dan'),(6,'dan'),(7,'eli'),(8,'fay'),(9,'gus'),(10,'hal'),(11,'ivy'),(12,'ivy');"
    )
    st.write_config(
        {
            **st.read_config(),
            "sources": [{"name": "mr_src"}],
            "link_mode": "dedupe_only",
            "comparisons": [comp],
            "blocking": ['l."fn" = r."fn"'],
        }
    )
    with st.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="h_mr",
                    applied=True,
                    threshold_weight=2.4,
                    settings_json=s_json,
                ),
                LabelSet(id="ls_mr", name="MR", kind="human"),
            ]
        )
        s.commit()
    return st


def test_multi_round_retrain_matches_single_batch_bayes_and_chains_parent_mv(tmp_path: Path) -> None:
    """Verify multi-round retraining anchors m and threshold shrinkage to EM root v1 while using parent_mv for lineage and baseline_f1."""
    comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {
                "sql_condition": '"fn_l" = "fn_r"',
                "m_probability": 0.6,
                "u_probability": 0.1,
                "tf_adjustment_column": "fn",
                "tf_adjustment_weight": 1.0,
            },
            {"sql_condition": "ELSE", "m_probability": 0.4, "u_probability": 0.9},
        ],
    }
    s_json = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.1,
        "comparisons": [comp],
        "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
    }
    r1_pairs = [("1", "2", 1.0), ("1", "3", 1.0), ("2", "4", 1.0), ("3", "4", 0.0), ("4", "5", 0.0)]
    r2_pairs = [("5", "6", 1.0), ("11", "12", 1.0), ("5", "7", 1.0), ("7", "8", 0.0), ("9", "10", 0.0)]

    st_seq = _seed_bayes_store(tmp_path / "seq", comp, s_json)
    st_one = _seed_bayes_store(tmp_path / "one", comp, s_json)
    try:
        with st_seq.get_sqlite_session() as s:
            s.add(ReviewRound(id="rr1", label_set_id="ls_mr", model_in_version="v1", status="ready_to_retrain"))
            s.add_all([_lbl(f"r1_{i}", "ls_mr", u1, u2, sc, "mr_src") for i, (u1, u2, sc) in enumerate(r1_pairs)])
            s.commit()
        _run_job(
            st_seq,
            "j_mr_1",
            "retrain_round",
            {"label_set_id": "ls_mr", "round_id": "rr1", "applied": True},
            tr_mod.run_retrain_round_job,
        )

        with st_seq.get_sqlite_session() as s:
            s.add(ReviewRound(id="rr2", label_set_id="ls_mr", model_in_version="v2", status="ready_to_retrain"))
            s.add_all([_lbl(f"r2_{i}", "ls_mr", u1, u2, sc, "mr_src") for i, (u1, u2, sc) in enumerate(r2_pairs)])
            s.commit()
        _run_job(
            st_seq,
            "j_mr_2",
            "retrain_round",
            {"label_set_id": "ls_mr", "round_id": "rr2"},
            tr_mod.run_retrain_round_job,
        )
        _run_job(st_seq, "j_mr_3", "retrain_round", {"label_set_id": "ls_mr"}, tr_mod.run_retrain_round_job)

        with st_one.get_sqlite_session() as s:
            s.add_all(
                [
                    _lbl(f"all_{i}", "ls_mr", u1, u2, sc, "mr_src")
                    for i, (u1, u2, sc) in enumerate([*r1_pairs, *r2_pairs])
                ]
            )
            s.commit()
        _run_job(st_one, "j_one", "retrain_round", {"label_set_id": "ls_mr"}, tr_mod.run_retrain_round_job)

        with st_seq.get_sqlite_session() as s_seq, st_one.get_sqlite_session() as s_one:
            v3 = s_seq.get(ModelVersion, "v3")
            v4 = s_seq.get(ModelVersion, "v4")
            v_single = s_one.get(ModelVersion, "v2")
            assert v3 is not None
            assert v4 is not None
            assert v_single is not None
            assert v3.parent_version == "v2"
            assert v4.parent_version == "v3"
            m_seq = [
                lv["m_probability"]
                for lv in v3.settings_json["comparisons"][0]["comparison_levels"]
                if not lv.get("is_null_level")
            ]
            m_one = [
                lv["m_probability"]
                for lv in v_single.settings_json["comparisons"][0]["comparison_levels"]
                if not lv.get("is_null_level")
            ]
            assert m_seq == pytest.approx(m_one, abs=1e-9)
            assert v3.threshold_weight == pytest.approx(v_single.threshold_weight, abs=1e-9)
            assert v4.threshold_weight == pytest.approx(v_single.threshold_weight, abs=1e-9)
            assert v3.metrics_json["f1"] == pytest.approx(v_single.metrics_json["f1"])
            assert "baseline_f1" in v3.metrics_json
            assert (st_seq.cache_dir / "tf_fn.parquet").is_file()
    finally:
        st_seq.close()
        st_one.close()


def test_select_retrain_threshold_metrics_evaluates_at_thr_w_unconditionally() -> None:
    """Verify _select_retrain_threshold_metrics picks smallest truth_threshold >= thr_w (or zero-match above fallback) even when not has_enough."""
    recs = [
        {"truth_threshold": -1.0, "f1": 1.0, "precision": 1.0, "recall": 1.0, "accuracy": 1.0, "p": 2.0, "n": 2.0},
        {"truth_threshold": 2.5, "f1": 0.5, "precision": 1.0, "recall": 0.33, "accuracy": 0.75, "p": 2.0, "n": 2.0},
        {"truth_threshold": 4.0, "f1": 0.2, "precision": 1.0, "recall": 0.11, "accuracy": 0.60, "p": 2.0, "n": 2.0},
    ]
    metrics_low, thr_low = tr_mod._select_retrain_threshold_metrics(
        recs, pos_cnt=1, neg_cnt=1, parent_thr=2.4, thr_w=2.4, saved={}
    )
    assert thr_low == pytest.approx(2.4)
    assert metrics_low["f1"] == pytest.approx(0.5)
    assert {"f0_5", "f2", "mcc", "pr_auc"} <= set(metrics_low)

    metrics_hi, thr_hi = tr_mod._select_retrain_threshold_metrics(
        recs, pos_cnt=1, neg_cnt=0, parent_thr=5.0, thr_w=5.0, saved={}
    )
    assert thr_hi == pytest.approx(5.0)
    assert metrics_hi["f1"] == pytest.approx(0.0)
    assert metrics_hi["accuracy"] == pytest.approx(0.5)


def test_retrain_all_unsure_and_unsure_override_raise_422_empty_label_set(t_store: ProjectStore) -> None:
    """Verify all-Unsure label sets and human Unsure overriding imported positive labels raise 422 EMPTY_LABEL_SET."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE uns_src (unique_id VARCHAR, fn VARCHAR); INSERT INTO uns_src VALUES ('1','Ada'),('2','Ada');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "uns_src"}],
            "comparisons": [_exact("fn")],
            "blocking": ['l."fn" = r."fn"'],
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_uns", name="UnsureOnly", kind="human"),
                LabelSet(id="ls_imp_u", name="ImpU", kind="imported"),
                LabelSet(id="ls_ovr", name="OvrU", kind="human"),
            ]
        )
        s.flush()
        s.add(
            Label(
                id="lu1",
                label_set_id="ls_uns",
                uid_l="1",
                src_l="uns_src",
                uid_r="2",
                src_r="uns_src",
                clerical_match_score=None,
                reviewer="u",
                queue_source="al",
            )
        )
        s.add(
            Label(
                id="li1",
                label_set_id="ls_imp_u",
                uid_l="1",
                src_l="uns_src",
                uid_r="2",
                src_r="uns_src",
                clerical_match_score=1.0,
                reviewer="imp",
                queue_source="imported",
            )
        )
        s.add(
            Label(
                id="lo1",
                label_set_id="ls_ovr",
                uid_l="1",
                src_l="default",
                uid_r="2",
                src_r="default",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="al",
            )
        )
        s.commit()

    with pytest.raises(FuseProblemError) as exc_uns:
        _run_job(t_store, "j_uns_1", "retrain_round", {"label_set_id": "ls_uns"}, tr_mod.run_retrain_round_job)
    assert exc_uns.value.status_code == 422
    assert exc_uns.value.code == "EMPTY_LABEL_SET"

    with t_store.get_sqlite_session() as s:
        s.add(
            Label(
                id="lo2",
                label_set_id="ls_ovr",
                uid_l="2",
                src_l="default",
                uid_r="1",
                src_r="default",
                clerical_match_score=None,
                reviewer="u",
                queue_source="al",
            )
        )
        s.commit()
    with pytest.raises(FuseProblemError) as exc_ovr:
        _run_job(t_store, "j_uns_2", "retrain_round", {"label_set_id": "ls_ovr"}, tr_mod.run_retrain_round_job)
    assert exc_ovr.value.status_code == 422
    assert exc_ovr.value.code == "EMPTY_LABEL_SET"
    assert tr_mod._resolve_retrain_prior(t_store, None) == (None, tr_mod.DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT)
    with t_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v_lbl_root",
                parent_version=None,
                kind="labels",
                threshold_weight=1.1,
                settings_json={"comparisons": [_exact("fn")]},
            )
        )
        s.commit()
    assert tr_mod._resolve_retrain_prior(t_store, "v_lbl_root") == (None, tr_mod.DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT)


def test_retrain_uncalibrated_parent_anchor_empty_pool_none_and_ubigint_hugeint_pks(
    t_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify uncalibrated 2.4 anchor skip + max_pos_weight clamp (#3), 0-row pool -> (None, None) (#7-partA), and UBIGINT/HUGEINT PKs (#11)."""
    # Arrange
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE ub_rt (unique_id UBIGINT, fn VARCHAR); "
        "INSERT INTO ub_rt VALUES "
        "(10000000000000000001, 'ada'), (10000000000000000002, 'ada'), "
        "(10000000000000000003, 'bob'), (10000000000000000004, 'bob'), "
        "(10000000000000000005, 'cam'), (10000000000000000006, 'dan');"
    )
    comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.8, "u_probability": 0.2},
            {"sql_condition": "ELSE", "m_probability": 0.2, "u_probability": 0.8},
        ],
    }
    s_json = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.05,
        "comparisons": [comp],
        "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
    }
    bhash = "bh_empty_pool"
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "ub_rt"}],
            "link_mode": "dedupe_only",
            "active_blocking_hash": bhash,
            "comparisons": [comp],
            "blocking": ['l."fn" = r."fn"'],
        }
    )
    pdir = t_store.pairs_dir / bhash / "pool"
    pdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "unique_id_l": pa.array([], type=pa.uint64()),
                "unique_id_r": pa.array([], type=pa.uint64()),
                "match_weight": pa.array([], type=pa.float64()),
            }
        ),
        pdir / "review_pool_v1.parquet",
    )

    u = [f"1000000000000000000{i}" for i in range(1, 7)]
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash=bhash,
                    applied=True,
                    threshold_weight=2.4,
                    settings_json=s_json,
                ),
                LabelSet(id="ls_ub", name="UB", kind="human"),
                ReviewRound(id="rr_ub", label_set_id="ls_ub", model_in_version="v1", status="ready_to_retrain"),
            ]
        )
        s.flush()
        s.add_all(
            [
                _lbl("lub1", "ls_ub", u[0], u[1], 1.0, "ub_rt"),
                _lbl("lub2", "ls_ub", u[2], u[3], 1.0, "ub_rt"),
                _lbl("lub3", "ls_ub", u[0], u[4], 0.0, "ub_rt"),
                _lbl("lub4", "ls_ub", u[2], u[5], 0.0, "ub_rt"),
            ]
        )
        s.commit()

    con.execute(
        "CREATE TABLE hg_rt (unique_id UHUGEINT, fn VARCHAR); INSERT INTO hg_rt VALUES (20000000000000000000000000000000000001::UHUGEINT, 'ada');"
    )

    # Act
    _run_job(
        t_store,
        "j_ub_rt",
        "retrain_round",
        {"label_set_id": "ls_ub", "round_id": "rr_ub"},
        tr_mod.run_retrain_round_job,
    )
    hg_tbl = tr_mod._register_labels_table(
        con,
        {"hg_rt": "hg_rt"},
        {"sources": [{"name": "hg_rt"}]},
        None,
        "ls_hg",
        [
            {
                "unique_id_l": "20000000000000000000000000000000000001",
                "source_dataset_l": "hg_rt",
                "unique_id_r": "20000000000000000000000000000000000001",
                "source_dataset_r": "hg_rt",
                "clerical_match_score": 1.0,
            }
        ],
    )
    try:
        hg_type = str(con.execute(f'DESCRIBE "{hg_tbl}"').fetchall()[0][1]).upper()
        hg_val = con.execute(f'SELECT CAST(unique_id_l AS VARCHAR) FROM "{hg_tbl}"').fetchone()
    finally:
        con.execute(f'DROP TABLE IF EXISTS "{hg_tbl}"')

    # Assert
    with t_store.get_sqlite_session() as s:
        v2 = s.get(ModelVersion, "v2")
        rr = s.get(ReviewRound, "rr_ub")
        assert v2 is not None
        assert rr is not None
        assert v2.threshold_weight < 0.0
        assert v2.metrics_json["f1"] == pytest.approx(1.0)
        assert {"f0_5", "f2", "mcc", "pr_auc"} <= set(v2.metrics_json)
        assert rr.pool_pair_flips is None
        assert rr.pool_flip_rate is None
    assert hg_type == "UHUGEINT"
    assert hg_val == ("20000000000000000000000000000000000001",)
    del tmp_path


def test_retrain_label_colon_orientation_missing_round_and_error_guards(t_store: ProjectStore, tmp_path: Path) -> None:
    """Verify native colon UIDs, swapped pair orientation, queue_source preservation, and missing-round/comparison guards."""
    # Arrange
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_col (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_col VALUES ('col:raw:1', 'Ada'), ('col:raw:2', 'Bob'), ('3', 'Cam');"
    )
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "col"}], "comparisons": [], "blocking": []})

    # Act: native colon UID preservation + pair orientation swap + queue_source propagation
    lbl_rows = [
        {
            "unique_id_l": "col:raw:2",
            "source_dataset_l": "src_col",
            "unique_id_r": "col:raw:1",
            "source_dataset_r": "src_col",
            "clerical_match_score": 0.0,
            "queue_source": "uncertain",
        },
        {
            "unique_id_l": "col:3",
            "source_dataset_l": "col",
            "unique_id_r": "col:raw:1",
            "source_dataset_r": "col",
            "clerical_match_score": 1.0,
            "queue_source": "random",
        },
    ]
    tbl = tr_mod._register_labels_table(con, {"col": "src_col"}, t_store.read_config(), None, "ls_col_or", lbl_rows)
    try:
        got = con.execute(
            f'SELECT unique_id_l, unique_id_r, clerical_match_score, queue_source FROM "{tbl}" ORDER BY clerical_match_score'
        ).fetchall()
    finally:
        con.execute(f'DROP TABLE IF EXISTS "{tbl}"')

    # Assert
    assert got == [("col:raw:1", "col:raw:2", 0.0, "uncertain"), ("3", "col:raw:1", 1.0, "random")]

    # Missing label_set_id / missing comparisons / missing round_id / corrupt parquet guards
    with pytest.raises(ValueError, match="label_set_id is required"):
        _run_job(t_store, "j_no_lsid", "retrain_round", {}, tr_mod.run_retrain_round_job)

    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_nocmp", name="NoCmp", kind="human"))
        s.flush()
        s.add(_lbl("lnc1", "ls_nocmp", "3", "col:raw:1", 1.0, "col"))
        s.commit()
    with pytest.raises(ValueError, match="Comparisons are required"):
        _run_job(t_store, "j_rt_nocmp", "retrain_round", {"label_set_id": "ls_nocmp"}, tr_mod.run_retrain_round_job)

    tr_mod._update_round_on_retrain(con, t_store, None, "nonexistent_round", "v2", 0.0)
    tr_mod._persist_completed_round(t_store, "nonexistent_round", "v2", 0, 0.0)
    tr_mod._drop_linker_only(con, None)
    bad_pq = tmp_path / "corrupt.parquet"
    bad_pq.write_bytes(b"not-parquet")
    assert tr_mod._parquet_has_rows(bad_pq) is False
    assert tr_mod._parquet_has_rows(tmp_path / "missing.parquet") is False
    with t_store.get_sqlite_session() as s:
        assert tr_mod._get_model_version(s, None) is None


def test_threshold_clamping_rec_selection_and_calibration_anchor_boundaries(t_store: ProjectStore) -> None:
    """Verify exact boundaries of _clamp_shrunk_threshold, _rec_at_threshold, _select_retrain_threshold_metrics, and _is_calibrated_threshold."""
    # _clamp_shrunk_threshold: tp>0, f1>0 fallback, tn>0 vs no sep_rows, rounding, and lo>hi
    recs_sep = [
        {"truth_threshold": -1.26, "tp": 2.0, "tn": 1.0, "f1": 0.5},
        {"truth_threshold": 2.34, "tp": 1.0, "tn": 2.0, "f1": 0.8},
    ]
    assert tr_mod._clamp_shrunk_threshold(recs_sep, 1.0, 5.0) == pytest.approx(2.3)
    assert tr_mod._clamp_shrunk_threshold(recs_sep, 1.0, -5.0) == pytest.approx(-1.2)
    assert tr_mod._clamp_shrunk_threshold(recs_sep, 1.0, 0.5) == pytest.approx(0.5)
    recs_f1_only = [{"truth_threshold": 1.5, "tp": 0.0, "tn": 0.0, "f1": 0.6}]
    assert tr_mod._clamp_shrunk_threshold(recs_f1_only, 2.0, 0.0) == pytest.approx(1.5)
    recs_lo_gt_hi = [
        {"truth_threshold": 1.24, "tp": 1.0, "tn": 0.0, "f1": 0.5},
        {"truth_threshold": 1.26, "tp": 0.0, "tn": 1.0, "f1": 0.0},
    ]
    assert tr_mod._clamp_shrunk_threshold(recs_lo_gt_hi, 1.26, 1.2) == pytest.approx(1.2)

    # _rec_at_threshold exact tolerance & fallback accuracy
    r_at = tr_mod._rec_at_threshold(
        [{"truth_threshold": 1.0 - 1e-6, "f1": 0.9}, {"truth_threshold": 2.0, "f1": 0.4}], 1.0
    )
    assert r_at["f1"] == pytest.approx(0.9)
    r_miss = tr_mod._rec_at_threshold([{"truth_threshold": 1.0 - 2e-5, "p": 3.0, "n": 1.0}], 1.0)
    assert (r_miss["truth_threshold"], r_miss["f1"], r_miss["accuracy"]) == (
        pytest.approx(1.0),
        0.0,
        pytest.approx(0.25),
    )
    r_empty = tr_mod._rec_at_threshold([], 1.5)
    assert (r_empty["truth_threshold"], r_empty["accuracy"]) == (pytest.approx(1.5), 0.0)

    # _select_retrain_threshold_metrics: has_enough boundaries, anchor shrinkage, mcc/phi, baseline_f1
    recs_m = [
        {
            "truth_threshold": -2.0,
            "tp": 2.0,
            "tn": 0.0,
            "fp": 2.0,
            "fn": 0.0,
            "p": 2.0,
            "n": 2.0,
            "f1": 0.66,
            "precision": 0.5,
            "recall": 1.0,
            "accuracy": 0.5,
            "phi": 0.2,
        },
        {
            "truth_threshold": 0.0,
            "tp": 2.0,
            "tn": 2.0,
            "fp": 0.0,
            "fn": 0.0,
            "p": 2.0,
            "n": 2.0,
            "f1": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "accuracy": 1.0,
            "mcc": 0.91,
            "phi": 0.5,
        },
        {
            "truth_threshold": 2.0,
            "tp": 1.0,
            "tn": 2.0,
            "fp": 0.0,
            "fn": 1.0,
            "p": 2.0,
            "n": 2.0,
            "f1": 0.66,
            "precision": 1.0,
            "recall": 0.5,
            "accuracy": 0.75,
            "phi": 0.4,
        },
    ]
    _, thr_p1 = tr_mod._select_retrain_threshold_metrics(
        recs_m, pos_cnt=1, neg_cnt=2, parent_thr=2.0, thr_w=2.0, saved={}
    )
    _, thr_n1 = tr_mod._select_retrain_threshold_metrics(
        recs_m, pos_cnt=2, neg_cnt=1, parent_thr=2.0, thr_w=2.0, saved={}
    )
    assert thr_p1 == pytest.approx(2.0)
    assert thr_n1 == pytest.approx(2.0)
    m_shr, thr_shr = tr_mod._select_retrain_threshold_metrics(
        recs_m, pos_cnt=10, neg_cnt=15, parent_thr=2.0, thr_w=2.0, saved={"baseline_f1": 0.8}, anchor_thr=2.0
    )
    assert thr_shr == pytest.approx(1.2)
    assert m_shr["baseline_f1"] == pytest.approx(0.8)
    m_full, thr_full = tr_mod._select_retrain_threshold_metrics(
        recs_m, pos_cnt=30, neg_cnt=30, parent_thr=2.0, thr_w=2.0, saved={"baseline_f1": float("nan")}, anchor_thr=2.0
    )
    assert thr_full == pytest.approx(0.0)
    assert m_full["mcc"] == pytest.approx(0.91)
    assert "baseline_f1" not in m_full
    m_no_anc, thr_no_anc = tr_mod._select_retrain_threshold_metrics(
        recs_m, pos_cnt=2, neg_cnt=2, parent_thr=2.0, thr_w=2.0, saved={}
    )
    assert thr_no_anc == pytest.approx(0.0)
    assert m_no_anc["f1"] == pytest.approx(1.0)

    # _is_calibrated_threshold & _resolve_parent_threshold_anchor
    assert tr_mod._is_calibrated_threshold(None) is False
    assert tr_mod._is_calibrated_threshold(ModelVersion(version="a", kind="em", threshold_weight=None)) is False
    assert (
        tr_mod._is_calibrated_threshold(
            ModelVersion(version="b", kind="em", threshold_weight=2.4, label_count=0, settings_json={})
        )
        is False
    )
    assert (
        tr_mod._is_calibrated_threshold(
            ModelVersion(version="c", kind="em", threshold_weight=2.4 + 2e-9, label_count=0, settings_json={})
        )
        is True
    )
    assert (
        tr_mod._is_calibrated_threshold(
            ModelVersion(version="d", kind="labels", threshold_weight=2.4, label_count=0, settings_json={})
        )
        is True
    )
    assert (
        tr_mod._is_calibrated_threshold(
            ModelVersion(version="e", kind="em", threshold_weight=2.4, label_count=1, settings_json={})
        )
        is True
    )
    assert (
        tr_mod._is_calibrated_threshold(
            ModelVersion(
                version="f",
                kind="em",
                threshold_weight=2.4,
                label_count=0,
                settings_json={"__fuse_threshold_calibrated": True},
            )
        )
        is True
    )
    assert tr_mod._resolve_parent_threshold_anchor(t_store, None) is None
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", threshold_weight=2.4, label_count=0, settings_json={}),
                ModelVersion(
                    version="v2",
                    kind="labels",
                    parent_version="v1",
                    threshold_weight=1.1,
                    label_count=4,
                    settings_json={},
                ),
                ModelVersion(version="v3", kind="em", threshold_weight=1.5, label_count=0, settings_json={}),
                ModelVersion(
                    version="v4",
                    kind="labels",
                    parent_version="v3",
                    threshold_weight=0.7,
                    label_count=4,
                    settings_json={},
                ),
            ]
        )
        s.commit()
    assert tr_mod._resolve_parent_threshold_anchor(t_store, "v1") == pytest.approx(2.4)
    assert tr_mod._resolve_parent_threshold_anchor(t_store, "v2") == pytest.approx(2.4)
    assert tr_mod._resolve_parent_threshold_anchor(t_store, "v3") == pytest.approx(1.5)
    assert tr_mod._resolve_parent_threshold_anchor(t_store, "v4") == pytest.approx(1.5)


def test_retrain_parent_prior_cycle_source_maps_and_stage_helpers(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _resolve_retrain_parent, _resolve_retrain_prior cycle guard, _populate_label_source_maps, _retrain_estimate_m_stage, and _retrain_evaluate_thresholds_stage."""
    from datetime import UTC, datetime, timedelta

    t0 = datetime.now(UTC)
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1", kind="em", applied=True, threshold_weight=1.5, settings_json={"k": 1}, created_at=t0
                ),
                ModelVersion(
                    version="v2",
                    parent_version="v1",
                    kind="labels",
                    applied=False,
                    threshold_weight=0.8,
                    settings_json={"k": 2},
                    created_at=t0 + timedelta(seconds=10),
                ),
                LabelSet(id="ls_pp", name="PP", kind="human"),
                LabelSet(id="ls_imp_pp", name="ImpPP", kind="imported"),
                ReviewRound(
                    id="rr_pp",
                    label_set_id="ls_pp",
                    model_in_version="v1",
                    model_out_version="v2",
                    status="completed",
                    started_at=t0,
                    finished_at=t0 + timedelta(seconds=10),
                ),
                ReviewRound(
                    id="rr_ho_pp",
                    label_set_id="ls_pp",
                    model_in_version="v1",
                    status="in_progress",
                    metrics_delta_json={"kind": "holdout_4band"},
                ),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    id="lp1",
                    label_set_id="ls_pp",
                    uid_l="1",
                    src_l="s",
                    uid_r="2",
                    src_r="s",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="random",
                ),
                Label(
                    id="li1",
                    label_set_id="ls_imp_pp",
                    uid_l="1",
                    src_l="s",
                    uid_r="2",
                    src_r="s",
                    clerical_match_score=0.0,
                    reviewer="i",
                    queue_source="imported",
                ),
                Label(
                    id="li2",
                    label_set_id="ls_imp_pp",
                    uid_l="3",
                    src_l="s",
                    uid_r="4",
                    src_r="s",
                    clerical_match_score=0.0,
                    reviewer="i",
                    queue_source="imported",
                ),
            ]
        )
        s.commit()

        assert tr_mod._resolve_retrain_parent(s, "ls_pp", None) is not None
        assert tr_mod._resolve_retrain_parent(s, "ls_pp", None).version == "v2"  # type: ignore[union-attr]
        assert tr_mod._resolve_retrain_parent(s, "ls_pp", "rr_pp").version == "v1"  # type: ignore[union-attr]
        with pytest.raises(FuseProblemError) as e_ho:
            tr_mod._resolve_retrain_parent(s, "ls_pp", "rr_ho_pp")
        assert e_ho.value.code == "HOLDOUT_RETRAIN_FORBIDDEN"
        rows = tr_mod._query_retrain_label_rows(s, "ls_pp")
        assert [(r["unique_id_l"], r["clerical_match_score"], r["queue_source"]) for r in rows] == [
            ("1", 1.0, "random"),
            ("3", 0.0, "imported"),
        ]

    # _resolve_retrain_prior walks labels chain to EM root and guards cycles
    pr_s, pr_t = tr_mod._resolve_retrain_prior(t_store, "v2")
    assert pr_s == {"k": 1}
    assert pr_t == pytest.approx(1.5)
    with t_store.get_sqlite_session() as s:
        s.execute(text("PRAGMA foreign_keys = OFF"))
        s.add_all(
            [
                ModelVersion(version="vc1", parent_version="vc2", kind="labels", settings_json={"c": 1}),
                ModelVersion(version="vc2", parent_version="vc1", kind="labels", settings_json={"c": 2}),
            ]
        )
        s.add(Job(id="j_stg_dir", kind="retrain_round", status="running", params_json={}))
        s.commit()
        s.execute(text("PRAGMA foreign_keys = ON"))
    c_s, c_t = tr_mod._resolve_retrain_prior(t_store, "vc1")
    m_s, m_t = tr_mod._resolve_retrain_prior(t_store, "v_missing")
    assert (c_s, m_s) == (None, None)
    assert c_t == pytest.approx(2.4)
    assert m_t == pytest.approx(2.4)

    # _populate_label_source_maps alias mapping
    sm, sm_lo = tr_mod._populate_label_source_maps(
        {"crm": "norm_crm", "erp": "src_erp"},
        {"sources": ["skip", {"name": "crm", "alias": "CustCRM", "table": "src_crm"}]},
    )
    assert sm["CustCRM"] == "crm"
    assert sm_lo["custcrm"] == "crm"
    assert sm_lo["src_custcrm"] == "crm"

    # _retrain_estimate_m_stage & _retrain_evaluate_thresholds_stage direct branches
    calls: list[str] = []
    monkeypatch.setattr(tr_mod, "estimate_m_from_pairwise_labels", lambda *_a, **_kw: calls.append("m"))
    monkeypatch.setattr(
        splink_training, "evaluate_thresholds_from_labels", lambda *_a, **_kw: [{"truth_threshold": 1.5, "f1": 0.77}]
    )
    lnk_fake = SimpleNamespace(_settings_obj=SimpleNamespace(as_dict=lambda: {"link_type": "dedupe_only"}))
    ctx = JobContext("j_stg_dir", "retrain_round", {}, t_store, threading.Event())
    saved: dict[str, Any] = {}
    ckpt = tmp_path / "stg.json"
    tr_mod._retrain_estimate_m_stage(ctx, lnk_fake, "lbls", 5, True, "v1", 1.24, saved, ckpt, baseline_fn=None)
    assert calls == ["m"]
    assert saved["baseline_f1"] == pytest.approx(0.77)
    assert saved["threshold_weight"] == pytest.approx(1.2)
    monkeypatch.setattr(splink_training, "evaluate_thresholds_from_labels", lambda *_a, **_kw: [])
    m_empty, tw_empty = tr_mod._retrain_evaluate_thresholds_stage(ctx, lnk_fake, "lbls", 5, 2, 3, 1.2, saved, ckpt)
    assert tw_empty == pytest.approx(1.2)
    assert m_empty["f1"] == 0.0


def test_retrain_threshold_and_clamp_exact() -> None:
    """Verify exact boundaries of _rec_at_threshold, _select_retrain_threshold_metrics, and _clamp_shrunk_threshold."""
    fb0 = tr_mod._rec_at_threshold([{"truth_threshold": -5.0, "p": 2.0, "n": 0.0}], 1.0)
    assert fb0 == {
        "truth_threshold": 1.0,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f0_5": 0.0,
        "f2": 0.0,
        "phi": 0.0,
        "accuracy": 0.0,
    }
    assert tr_mod._rec_at_threshold([{"truth_threshold": -5.0, "p": 0.0, "n": 2.0}], 1.0)["accuracy"] == pytest.approx(
        1.0
    )

    zero_f1: list[dict[str, Any]] = [
        {"truth_threshold": -1.0, "f1": 0.0, "accuracy": 0.5, "p": 1.0, "n": 1.0},
        {"truth_threshold": None, "f1": 0.0},
    ]
    mz, tz = tr_mod._select_retrain_threshold_metrics(
        zero_f1, pos_cnt=5, neg_cnt=5, parent_thr=2.0, thr_w=2.0, saved={}
    )
    assert tz == pytest.approx(2.0)
    assert all(mz[k] == 0.0 for k in ("f1", "precision", "recall", "f0_5", "f2", "mcc", "pr_auc"))
    tie_recs: list[dict[str, Any]] = [
        {"truth_threshold": 0.0, "tp": 2.0, "tn": 1.0, "f1": 0.8, "accuracy": 0.7, "phi": 0.3},
        {"truth_threshold": 1.0, "tp": 2.0, "tn": 2.0, "f1": 0.8, "accuracy": 0.9, "phi": 0.6},
        {"truth_threshold": 1.24, "tp": 2.0, "tn": 2.0, "f1": 0.9, "accuracy": 0.9, "phi": 0.7},
        {"truth_threshold": 2.0, "tp": 1.0, "tn": 2.0, "f1": 0.7, "accuracy": 0.7, "phi": 0.4},
    ]
    m_tie, t_tie = tr_mod._select_retrain_threshold_metrics(
        tie_recs, pos_cnt=5, neg_cnt=5, parent_thr=2.0, thr_w=2.0, saved={}, anchor_thr=2.0
    )
    assert t_tie == pytest.approx(1.8)
    assert m_tie["mcc"] == pytest.approx(0.4)
    _, t_raw = tr_mod._select_retrain_threshold_metrics(
        tie_recs, pos_cnt=5, neg_cnt=5, parent_thr=2.0, thr_w=2.0, saved={}, anchor_thr=None
    )
    assert t_raw == pytest.approx(1.2)

    assert tr_mod._clamp_shrunk_threshold(
        [{"truth_threshold": 0.5, "tp": 0.0, "tn": 0.0, "f1": 0.0}], 1.44, 0.5
    ) == pytest.approx(1.4)
    assert tr_mod._clamp_shrunk_threshold(
        [{"truth_threshold": 1.0, "tp": 1.0, "tn": 1.0, "f1": 0.5}], 1.0, 2.0
    ) == pytest.approx(1.0)


def test_retrain_parent_baseline_counts_and_link_type_exact(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact boundaries of _compute_parent_baseline_f1, _count_registered_labels, _resolve_retrain_link_type, _finish_job, and _load_retrain_state."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_bf (unique_id INT, fn VARCHAR); INSERT INTO src_bf VALUES (1,'Ada'),(2,'Ada'),(3,'Bob');"
    )
    con.execute(
        "CREATE TABLE lbl_bf (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); INSERT INTO lbl_bf VALUES (1,2,1.0),(1,3,0.0),(2,3,0.5);"
    )
    assert tr_mod._count_registered_labels(con, "lbl_bf", "ls_bf") == (2, 1, 3)
    con.execute(
        "CREATE TABLE lbl_bf_empty (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); INSERT INTO lbl_bf_empty VALUES (1,2,NULL),(2,3,CAST('nan' AS DOUBLE));"
    )
    with pytest.raises(FuseProblemError) as e_cnt:
        tr_mod._count_registered_labels(con, "lbl_bf_empty", "ls_bf")
    assert e_cnt.value.code == "EMPTY_LABEL_SET"

    eval_kw: list[dict[str, Any]] = []

    def _spy_eval(_lnk: Any, **kw: Any) -> list[dict[str, Any]]:
        eval_kw.append(kw)
        return [{"truth_threshold": 0.5, "f1": 0.88}]

    monkeypatch.setattr(splink_training, "evaluate_thresholds_from_labels", _spy_eval)
    s1 = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "comparisons": [_exact("fn")]}
    s2 = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.2,
        "comparisons": [_exact("fn")],
    }
    assert tr_mod._compute_parent_baseline_f1(
        con, t_store, {"bf": "src_bf"}, {}, {"bf": "src_bf"}, {}, SimpleNamespace(), "lbl_bf", s1, s1, 0.0
    ) == pytest.approx(0.88)
    assert eval_kw[-1]["match_weight_round_to_nearest"] == pytest.approx(0.1)
    assert tr_mod._compute_parent_baseline_f1(
        con, t_store, {"bf": "src_bf"}, {}, {"bf": "src_bf"}, {}, SimpleNamespace(), "lbl_bf", s2, s1, 0.0
    ) == pytest.approx(0.88)
    monkeypatch.setattr(splink_training, "evaluate_thresholds_from_labels", lambda *_a, **_kw: [])
    assert (
        tr_mod._compute_parent_baseline_f1(
            con, t_store, {"bf": "src_bf"}, {}, {"bf": "src_bf"}, {}, SimpleNamespace(), "lbl_bf", s1, s1, 0.0
        )
        is None
    )
    assert (
        tr_mod._compute_parent_baseline_f1(
            con, t_store, {"bf": "src_bf"}, {}, {"bf": "src_bf"}, {}, SimpleNamespace(), "lbl_bf", s2, s1, 0.0
        )
        is None
    )

    assert (
        tr_mod._resolve_retrain_link_type({"link_mode": "link_only"}, {"a": "t1", "b": "t2"}, "dedupe_only")
        == "link_only"
    )
    assert (
        tr_mod._resolve_retrain_link_type({"link_mode": "link_only"}, {"a": "t1", "b": "t2"}, "link_and_dedupe")
        == "link_and_dedupe"
    )
    assert tr_mod._resolve_retrain_link_type({"link_mode": "link_only"}, {"a": "t1"}, None) == "dedupe_only"
    baks: list[int] = []
    monkeypatch.setattr(t_store, "backup_sqlite", lambda: baks.append(1))
    ctx_fj = JobContext("j_fj", "retrain_round", {}, t_store, threading.Event())
    tr_mod._finish_job(ctx_fj, t_store, backup=False, applied=False)
    assert baks == []
    tr_mod._finish_job(ctx_fj, t_store, backup=True, applied=False)
    assert baks == [1]
    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_ho_st", name="HOSt", kind="holdout"))
        s.commit()
    with pytest.raises(FuseProblemError) as e_hos:
        tr_mod._load_retrain_state(t_store, "ls_ho_st")
    assert e_hos.value.code == "HOLDOUT_RETRAIN_FORBIDDEN"


def test_p4_retrain_parent_prior_quarantine_and_calibrated(t_store: ProjectStore) -> None:
    """Kill boundary mutants in _latest_round_out_model, _resolve_retrain_parent, _resolve_retrain_prior, _is_calibrated_threshold, _load_retrain_state, and _check_training_quarantine."""
    from datetime import UTC, datetime, timedelta

    from fused_engine.storage.models import ReviewRound

    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="u",
                    applied=False,
                    threshold_weight=1.1,
                    created_at=t0,
                    settings_json={"src": "u"},
                ),
                ModelVersion(
                    version="v2",
                    kind="labels",
                    parent_version="v1",
                    applied=False,
                    threshold_weight=2.4,
                    created_at=t0 + timedelta(seconds=1),
                    settings_json={"src": "l1"},
                ),
                ModelVersion(
                    version="v3",
                    kind="labels",
                    parent_version="v2",
                    applied=False,
                    threshold_weight=2.4,
                    created_at=t0 + timedelta(seconds=1),
                    settings_json={"src": "l2"},
                ),
                ModelVersion(
                    version="v4",
                    kind="em",
                    applied=False,
                    threshold_weight=2.4,
                    label_count=0,
                    created_at=t0 + timedelta(seconds=2),
                    settings_json={"src": "em"},
                ),
                ModelVersion(
                    version="v5",
                    kind="em",
                    applied=False,
                    threshold_weight=2.4,
                    label_count=2,
                    created_at=t0 + timedelta(seconds=1),
                    settings_json={"src": "em2"},
                ),
                LabelSet(id="ls_a", name="A", kind="human"),
                LabelSet(id="ls_b", name="B", kind="human"),
                LabelSet(id="ls_z", name="Z", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="r_a_ok",
                    label_set_id="ls_a",
                    model_in_version="v1",
                    model_out_version="v3",
                    status="completed",
                    started_at=t0,
                    finished_at=t0 + timedelta(seconds=1),
                ),
                ReviewRound(
                    id="r_a_ab",
                    label_set_id="ls_a",
                    model_in_version="v1",
                    model_out_version="v4",
                    status="aborted",
                    started_at=t0,
                    finished_at=t0 + timedelta(seconds=5),
                ),
                ReviewRound(
                    id="r_b_ok",
                    label_set_id="ls_b",
                    model_in_version="v1",
                    model_out_version="v5",
                    status="completed",
                    started_at=t0,
                    finished_at=t0 + timedelta(seconds=6),
                ),
                ReviewRound(
                    id="r_ho_4b",
                    label_set_id="ls_a",
                    model_in_version="v1",
                    status="completed",
                    metrics_delta_json={"kind": "holdout_4band"},
                ),
                ReviewRound(
                    id="r_act",
                    label_set_id="ls_a",
                    model_in_version="v1",
                    status="completed",
                    metrics_delta_json={"kind": "active"},
                ),
                Label(
                    id="lb_other",
                    label_set_id="ls_b",
                    uid_l="1",
                    src_l="default",
                    uid_r="2",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

    with t_store.get_sqlite_session() as s:
        m_la = tr_mod._latest_round_out_model(s, "ls_a")
        assert m_la is not None
        assert m_la.version == "v3"
        m_p1 = tr_mod._resolve_retrain_parent(s, "ls_a", None)
        assert m_p1 is not None
        assert m_p1.version == "v4"
        mv_v4 = s.get(ModelVersion, "v4")
        assert mv_v4 is not None
        mv_v4.created_at = t0 + timedelta(seconds=1)
        s.commit()
        m_p2 = tr_mod._resolve_retrain_parent(s, "ls_a", None)
        assert m_p2 is not None
        assert m_p2.version == "v5"
        mv_v2 = s.get(ModelVersion, "v2")
        assert mv_v2 is not None
        mv_v2.applied = True
        s.commit()
        m_p3 = tr_mod._resolve_retrain_parent(s, "ls_a", None)
        assert m_p3 is not None
        assert m_p3.version == "v3"
        with pytest.raises(FuseProblemError) as e_rp:
            tr_mod._resolve_retrain_parent(s, "ls_a", "r_ho_4b")
        assert e_rp.value.code == "HOLDOUT_RETRAIN_FORBIDDEN"
        tr_mod._check_training_quarantine(s, "ls_a", "r_act")
        with pytest.raises(FuseProblemError) as e_q:
            tr_mod._check_training_quarantine(s, "ls_a", "r_ho_4b")
        assert e_q.value.code == "HOLDOUT_RETRAIN_FORBIDDEN"
        assert (
            tr_mod._is_calibrated_threshold(s.get(ModelVersion, "v4")),
            tr_mod._is_calibrated_threshold(s.get(ModelVersion, "v5")),
            tr_mod._is_calibrated_threshold(s.get(ModelVersion, "v1")),
            tr_mod._is_calibrated_threshold(s.get(ModelVersion, "v2")),
        ) == (False, True, True, True)

    ps, pt = tr_mod._resolve_retrain_prior(t_store, "v3")
    assert ps == {"src": "u"}
    assert pt == pytest.approx(1.1)
    ps0, pt0 = tr_mod._resolve_retrain_prior(t_store, None)
    assert ps0 is None
    assert pt0 == pytest.approx(2.4)


def test_p4_load_retrain_state_empty_short_circuits_query(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill _load_retrain_state count-query comparison mutants by ensuring empty label sets skip _query_retrain_label_rows."""
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_a", name="A", kind="human"),
                LabelSet(id="ls_b", name="B", kind="human"),
                LabelSet(id="ls_z", name="Z", kind="human"),
            ]
        )
        s.flush()
        s.add(
            Label(
                id="lb_mid",
                label_set_id="ls_b",
                uid_l="1",
                src_l="default",
                uid_r="2",
                src_r="default",
                clerical_match_score=1.0,
                reviewer="r",
                queue_source="al",
            )
        )
        s.commit()
    q_calls: list[str] = []

    def _spy_q(_s: Any, lsid: str) -> list[dict[str, Any]]:
        q_calls.append(lsid)
        return []

    monkeypatch.setattr(tr_mod, "_query_retrain_label_rows", _spy_q)
    for empty_id in ("ls_a", "ls_z"):
        with pytest.raises(FuseProblemError) as e_lsz:
            tr_mod._load_retrain_state(t_store, empty_id)
        assert e_lsz.value.code == "EMPTY_LABEL_SET"
    assert q_calls == []


def test_p4_retrain_metrics_clamp_and_baseline_exact(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill boundary mutants in _rec_at_threshold, _clamp_shrunk_threshold, _compute_parent_baseline_f1, _count_registered_labels, and _retrain_evaluate_thresholds_stage."""
    assert tr_mod._rec_at_threshold([], 1.0)["accuracy"] == pytest.approx(0.0)
    assert tr_mod._rec_at_threshold([{"truth_threshold": -5.0, "p": 3.0, "n": 1.0}], 1.0)["accuracy"] == pytest.approx(
        0.25
    )
    assert tr_mod._rec_at_threshold(
        [{"truth_threshold": -5.0, "n": 2.0}, {"truth_threshold": -4.0, "p": 10.0, "n": 0.0}], 1.0
    )["accuracy"] == pytest.approx(1.0)
    assert tr_mod._rec_at_threshold(
        [{"truth_threshold": -5.0, "p": 2.0}, {"truth_threshold": -4.0, "p": 0.0, "n": 10.0}], 1.0
    )["accuracy"] == pytest.approx(0.0)
    assert tr_mod._clamp_shrunk_threshold(
        [
            {"truth_threshold": 3.0, "tp": 0.0, "f1": 0.5},
            {"truth_threshold": 5.0, "tp": 0.0, "f1": -0.5},
            {"truth_threshold": 6.0, "tp": 0.0},
        ],
        1.0,
        4.0,
    ) == pytest.approx(3.0)
    assert tr_mod._clamp_shrunk_threshold(
        [
            {"truth_threshold": 6.0},
            {"truth_threshold": 2.0, "tp": 1.0, "tn": 1.0, "f1": 0.0},
            {"truth_threshold": 4.0, "tp": 0.0, "f1": 0.5},
        ],
        1.0,
        3.0,
    ) == pytest.approx(2.0)
    assert tr_mod._clamp_shrunk_threshold(
        [
            {"truth_threshold": -1.0, "tp": 1.0, "tn": -1.0},
            {"truth_threshold": 0.0, "tp": 1.0, "tn": 0.0},
            {"truth_threshold": 1.0, "tp": 1.0, "tn": 1.0},
        ],
        2.0,
        0.2,
    ) == pytest.approx(1.0)
    assert tr_mod._clamp_shrunk_threshold([{"truth_threshold": 1.0, "tp": 1.0, "tn": 1.0}], 1.44, 0.5) == pytest.approx(
        1.0
    )
    _, t_m1 = tr_mod._select_retrain_threshold_metrics(
        [{"truth_threshold": 0.5}, {"truth_threshold": 1.5, "tp": 1.0, "tn": 1.0, "f1": 0.2, "accuracy": 0.2}],
        5,
        5,
        0.0,
        0.0,
        {},
        anchor_thr=None,
    )
    assert t_m1 == pytest.approx(1.5)
    _, t_m2 = tr_mod._select_retrain_threshold_metrics(
        [
            {"truth_threshold": 0.5, "tp": 1.0, "tn": 1.0, "f1": 0.2},
            {"truth_threshold": 1.5, "tp": 1.0, "tn": 1.0, "f1": 0.2, "accuracy": 0.1},
        ],
        5,
        5,
        0.0,
        0.0,
        {},
        anchor_thr=None,
    )
    assert t_m2 == pytest.approx(1.5)

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_p4r (unique_id INT, fn VARCHAR); INSERT INTO src_p4r VALUES (1,'Ada'),(2,'Ada'),(3,'Bob'),(4,'Cam');"
    )
    con.execute(
        "CREATE TABLE lbl_p4r (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); INSERT INTO lbl_p4r VALUES (1,2,1.0),(1,3,0.0),(2,3,2.0),(3,4,-1.0);"
    )
    assert tr_mod._count_registered_labels(con, "lbl_p4r", "ls_p4") == (1, 1, 2)
    none_con = SimpleNamespace(execute=lambda _sql: SimpleNamespace(fetchone=lambda: None))
    with pytest.raises(FuseProblemError) as e_none:
        tr_mod._count_registered_labels(none_con, "lbl_p4r", "ls_p4")
    assert e_none.value.code == "EMPTY_LABEL_SET"

    lnk_seen: list[Any] = []

    def _spy_eval(lnk: Any, **_kw: Any) -> list[dict[str, Any]]:
        lnk_seen.append(lnk)
        return [{"truth_threshold": 0.5, "f1": 0.75}]

    monkeypatch.setattr(splink_training, "evaluate_thresholds_from_labels", _spy_eval)
    sentinel_lnk = SimpleNamespace()
    s1 = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "comparisons": [_exact("fn")]}
    s2 = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.2,
        "comparisons": [_exact("fn")],
    }
    tr_mod._compute_parent_baseline_f1(
        con, t_store, {"p4r": "src_p4r"}, {}, {"p4r": "src_p4r"}, {}, sentinel_lnk, "lbl_p4r", None, s1, 0.0
    )
    assert lnk_seen[-1] is sentinel_lnk
    tr_mod._compute_parent_baseline_f1(
        con, t_store, {"p4r": "src_p4r"}, {}, {"p4r": "src_p4r"}, {}, sentinel_lnk, "lbl_p4r", s1, s1, 0.0
    )
    assert lnk_seen[-1] is sentinel_lnk
    tr_mod._compute_parent_baseline_f1(
        con, t_store, {"p4r": "src_p4r"}, {}, {"p4r": "src_p4r"}, {}, sentinel_lnk, "lbl_p4r", s2, s1, 0.0
    )
    assert lnk_seen[-1] is not sentinel_lnk

    monkeypatch.setattr(tr_mod, "_begin", lambda *_a: False)
    m_sk, t_sk = tr_mod._retrain_evaluate_thresholds_stage(
        JobContext("j_sk", "retrain_round", {}, t_store, threading.Event()),
        sentinel_lnk,
        "lbl_p4r",
        2,
        1,
        1,
        1.44,
        {},
        tmp_path / "sk.json",
    )
    assert m_sk == {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    assert t_sk == pytest.approx(1.4)


def test_p4_retrain_round_pos_only_neg_only_and_progress(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill boundary mutants in run_retrain_round_job pos_cnt>0, neg_cnt>0, and progress checkpoints."""
    from fused_engine.storage.models import ReviewRound

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_p4r (unique_id INT, fn VARCHAR); INSERT INTO src_p4r VALUES (1,'Ada'),(2,'Ada'),(3,'Bob'),(4,'Cam');"
    )
    s1 = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "comparisons": [_exact("fn")]}

    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "p4r"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.fn = r.fn"],
            "comparisons": [_exact("fn")],
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1", kind="em", blocking_hash="bh1", applied=True, threshold_weight=1.0, settings_json=s1
                ),
                LabelSet(id="ls_pos", name="P", kind="human"),
                LabelSet(id="ls_neg", name="N", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(id="rr_p4", label_set_id="ls_pos", model_in_version="v1", status="in_progress"),
                Label(
                    id="lp1",
                    label_set_id="ls_pos",
                    uid_l="1",
                    src_l="p4r",
                    uid_r="2",
                    src_r="p4r",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="random",
                ),
                Label(
                    id="ln1",
                    label_set_id="ls_neg",
                    uid_l="1",
                    src_l="p4r",
                    uid_r="3",
                    src_r="p4r",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="random",
                ),
                Job(
                    id="j_rp",
                    kind="retrain_round",
                    status="running",
                    params_json={"label_set_id": "ls_pos", "round_id": "rr_p4"},
                ),
                Job(id="j_rn", kind="retrain_round", status="running", params_json={"label_set_id": "ls_neg"}),
            ]
        )
        s.commit()

    stage_calls: list[str] = []
    prog: list[tuple[int, int]] = []
    monkeypatch.setattr(tr_mod, "estimate_m_from_pairwise_labels", lambda *_a, **_kw: stage_calls.append("m"))
    ctx_p = JobContext(
        "j_rp", "retrain_round", {"label_set_id": "ls_pos", "round_id": "rr_p4"}, t_store, threading.Event()
    )
    monkeypatch.setattr(ctx_p, "report_progress", lambda a, b: prog.append((int(a), int(b))))
    tr_mod.run_retrain_round_job(ctx_p)
    assert stage_calls == ["m"]
    assert prog == [(10, 100), (60, 100), (85, 100), (95, 100), (98, 100), (100, 100)]
    stage_calls.clear()
    tr_mod.run_retrain_round_job(
        JobContext("j_rn", "retrain_round", {"label_set_id": "ls_neg"}, t_store, threading.Event())
    )
    assert stage_calls == []


def test_p6_retrain_ver_rounds_labels_maps_and_uid_types_exact(t_store: ProjectStore) -> None:
    """Kill final surviving mutants in _ver_num, _latest_round_out_model, _resolve_retrain_parent, _query_retrain_label_rows, _populate_label_source_maps, _query_native_colon_uids, _normalize_label_side, _is_calibrated_threshold, and _register_labels_table."""
    from datetime import UTC, datetime, timedelta

    assert tr_mod._ver_num("no_digits") == 0
    assert (
        tr_mod._resolve_retrain_link_type({"link_mode": "link_only"}, {"a": "t1", "b": "t2", "c": "t3"}, "dedupe_only")
        == "link_only"
    )
    assert tr_mod._resolve_retrain_link_type({"link_mode": "link_only"}, {"a": "t1"}, "dedupe_only") == "dedupe_only"
    assert tr_mod._populate_label_source_maps({}, {}) == ({}, {})
    sm2, _ = tr_mod._populate_label_source_maps({"a": "t1", "b": "t2"}, {})
    assert "default" not in sm2
    assert tr_mod._normalize_label_side("1", "  srcA  ", {"srcA": "s1"}, {}, {}, {}) == ("1", "s1")
    assert tr_mod._normalize_label_side("1", None, {}, {}, {}, {}) == ("1", "default")

    t0 = datetime(2026, 2, 1, tzinfo=UTC)
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="u",
                    applied=True,
                    threshold_weight=2.4,
                    label_count=0,
                    created_at=t0,
                    settings_json={},
                ),
                ModelVersion(
                    version="v2",
                    kind="em",
                    applied=False,
                    threshold_weight=2.4,
                    label_count=-1,
                    created_at=t0,
                    settings_json={},
                ),
                ModelVersion(
                    version="v3",
                    kind="labels",
                    applied=False,
                    threshold_weight=1.0,
                    label_count=1,
                    created_at=t0,
                    settings_json={},
                ),
                LabelSet(id="ls_a", name="A", kind="human"),
                LabelSet(id="ls_b", name="B", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_a_new",
                    label_set_id="ls_a",
                    model_in_version="v1",
                    model_out_version="v3",
                    status="completed",
                    started_at=t0,
                    finished_at=t0 + timedelta(seconds=9),
                ),
                ReviewRound(
                    id="rr_b_low",
                    label_set_id="ls_b",
                    model_in_version="v1",
                    model_out_version="v2",
                    status="a_early",
                    started_at=t0,
                    finished_at=t0 + timedelta(seconds=1),
                ),
                ReviewRound(
                    id="rr_b_hi",
                    label_set_id="ls_b",
                    model_in_version="v1",
                    status="completed",
                    metrics_delta_json={"kind": "zzz"},
                ),
                ReviewRound(
                    id="rr_b_lo",
                    label_set_id="ls_b",
                    model_in_version="v1",
                    status="completed",
                    metrics_delta_json={"kind": "active"},
                ),
                Label(
                    id="ql1",
                    label_set_id="ls_a",
                    uid_l="u1",
                    src_l="srcA",
                    uid_r="u2",
                    src_r="srcB",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="random",
                ),
                Label(
                    id="ql2",
                    label_set_id="ls_a",
                    uid_l="u3",
                    src_l="",
                    uid_r="u4",
                    src_r="",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="random",
                ),
            ]
        )
        s.commit()

    with t_store.get_sqlite_session() as s:
        assert tr_mod._is_calibrated_threshold(s.get(ModelVersion, "v1")) is False
        assert tr_mod._is_calibrated_threshold(s.get(ModelVersion, "v2")) is False
        m_lb = tr_mod._latest_round_out_model(s, "ls_b")
        assert m_lb is not None
        assert m_lb.version == "v2"
        assert tr_mod._resolve_retrain_parent(s, "ls_b", "rr_b_hi") is not None
        assert tr_mod._resolve_retrain_parent(s, "ls_b", "rr_b_lo") is not None
        qrows = tr_mod._query_retrain_label_rows(s, "ls_a")
        assert [(r["source_dataset_l"], r["source_dataset_r"]) for r in qrows] == [
            ("default", "default"),
            ("srca", "srcb"),
        ]

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE t_col (unique_id VARCHAR, other VARCHAR); INSERT INTO t_col VALUES (NULL, 'x:y'), ('a:b', NULL);"
    )
    assert tr_mod._query_native_colon_uids(con, "t_col", "unique_id", ["x:y", "a:b"]) == {"a:b"}
    con.execute("CREATE TABLE t_int (unique_id INT, fn VARCHAR); INSERT INTO t_int VALUES (1, 'A');")
    con.execute("CREATE TABLE t_nouid (fn VARCHAR); INSERT INTO t_nouid VALUES ('B');")
    lbl_t = tr_mod._register_labels_table(
        con,
        {"a": "t_int", "b": "t_nouid"},
        {},
        {"unique_id_column_name": "unique_id"},
        "ls_mix",
        [
            {
                "unique_id_l": "1",
                "source_dataset_l": "a",
                "unique_id_r": "2",
                "source_dataset_r": "b",
                "clerical_match_score": 1.0,
            }
        ],
    )
    col_types = {str(r[0]): str(r[1]) for r in con.execute(f"DESCRIBE {lbl_t}").fetchall()}
    assert col_types["unique_id_l"] == "VARCHAR"


def test_p6_retrain_pool_meta_link_type_tf_and_f1_guard_exact(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill final surviving mutants in _rescore_round_pool, _load_round_in_meta, _rescore_round_if_eligible, _select_retrain_threshold_metrics, _compute_parent_baseline_f1, and run_retrain_round_job TF calls."""
    _, t_neg = tr_mod._select_retrain_threshold_metrics([{"truth_threshold": 0.5, "f1": -0.5}], 5, 5, 2.0, 2.0, {})
    _, t_miss = tr_mod._select_retrain_threshold_metrics([{"truth_threshold": 0.5}], 5, 5, 2.0, 2.0, {})
    assert t_neg == pytest.approx(2.0)
    assert t_miss == pytest.approx(2.0)

    seed_seen: list[int] = []

    def _spy_write_pool(_c: Any, _l: Any, _p: Any, _n: Any, _rid: str, _lt: Any, _hs: bool, seed: int) -> bool:
        seed_seen.append(seed)
        return False

    monkeypatch.setattr(tr_mod, "_write_rescored_pool", _spy_write_pool)
    tr_mod._rescore_round_pool(None, None, tmp_path / "p.parquet", tmp_path / "n.parquet", "r1", None, False, 1.0)
    assert seed_seen == [42]

    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="bh1",
                    applied=True,
                    threshold_weight=1.7,
                    settings_json={"comparisons": [_exact("fn")]},
                ),
                ModelVersion(
                    version="v2", kind="em", blocking_hash="bh1", applied=False, threshold_weight=None, settings_json={}
                ),
            ]
        )
        s.flush()
        s.add_all([LabelSet(id="ls_m", name="M", kind="human")])
        s.flush()
        s.add_all(
            [
                ReviewRound(id="rm_ok", label_set_id="ls_m", model_in_version="v1", status="in_progress"),
                ReviewRound(id="rm_none", label_set_id="ls_m", model_in_version="v2", status="in_progress"),
                Label(
                    id="lm1",
                    label_set_id="ls_m",
                    uid_l="1",
                    src_l="m",
                    uid_r="2",
                    src_r="m",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="random",
                ),
                Job(id="j_p6_rt", kind="retrain_round", status="running", params_json={"label_set_id": "ls_m"}),
            ]
        )
        s.commit()

    m_ok = tr_mod._load_round_in_meta(t_store, "rm_ok")
    assert m_ok is not None
    assert m_ok[3] == pytest.approx(1.7)
    monkeypatch.setattr(
        tr_mod,
        "_get_model_version",
        lambda _s, _v: SimpleNamespace(blocking_hash="bh", settings_json={}, threshold_weight=None),
    )
    m_none = tr_mod._load_round_in_meta(t_store, "rm_none")
    assert m_none is not None
    assert m_none[3] is None
    monkeypatch.setattr(tr_mod, "_get_model_version", lambda _s, _v: None)
    m_miss_mv = tr_mod._load_round_in_meta(t_store, "rm_none")
    assert m_miss_mv is not None
    assert m_miss_mv[3] is None
    monkeypatch.undo()
    assert tr_mod._load_round_in_meta(t_store, "rm_missing") is None

    t_store.pairs_dir.mkdir(parents=True, exist_ok=True)
    in_meta_ok = ("v1", "bh1", None, 1.0)
    in_meta_no = ("", "bh1", None, 1.0)
    assert tr_mod._rescore_round_if_eligible(
        None,
        cast("Any", SimpleNamespace(in_memory=True, pairs_dir=t_store.pairs_dir)),
        object(),
        "r",
        in_meta_ok,
        "v2",
        1.0,
        None,
        42,
    ) == (None, None)
    assert tr_mod._rescore_round_if_eligible(None, t_store, None, "r", in_meta_ok, "v2", 1.0, None, 42) == (None, None)
    assert tr_mod._rescore_round_if_eligible(None, t_store, object(), "r", in_meta_no, "v2", 1.0, None, 42) == (
        None,
        None,
    )

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_m (unique_id INT, fn VARCHAR); INSERT INTO src_m VALUES (1,'Ada'),(2,'Ada');")
    con.execute(
        "CREATE TABLE lbl_m (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); INSERT INTO lbl_m VALUES (1,2,1.0);"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "m"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.fn = r.fn"],
            "comparisons": [_exact("fn")],
        }
    )
    tf_kw: list[dict[str, Any]] = []
    monkeypatch.setattr(tr_mod, "materialize_tf_tables", lambda *_a, **kw: tf_kw.append(kw))
    s1 = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "comparisons": [_exact("fn")]}
    s2 = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.2,
        "comparisons": [_exact("fn")],
    }
    tr_mod._compute_parent_baseline_f1(
        con, t_store, {"m": "src_m"}, {}, {"m": "src_m"}, {}, SimpleNamespace(), "lbl_m", s2, s1, 0.0
    )
    assert (tf_kw[-1]["cache_dir"], tf_kw[-1]["force"]) == (t_store.cache_dir, False)
    tr_mod.run_retrain_round_job(
        JobContext("j_p6_rt", "retrain_round", {"label_set_id": "ls_m"}, t_store, threading.Event())
    )
    assert (tf_kw[-1]["cache_dir"], tf_kw[-1]["force"]) == (t_store.cache_dir, False)


@pytest.mark.parametrize("root_thr", [2.4, 1.5])
def test_multi_round_retrain_idempotence_for_m_and_threshold_weight(tmp_path: Path, root_thr: float) -> None:
    """Phase 2 Oracle (R1): (R1 then R2) == (R1 U R2) for both m and threshold_weight under calibrated and uncalibrated EM roots."""
    # Arrange
    comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.65, "u_probability": 0.12},
            {"sql_condition": "ELSE", "m_probability": 0.35, "u_probability": 0.88},
        ],
    }
    s_json = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.1,
        "comparisons": [comp],
        "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
    }
    r1_pairs = [("1", "2", 1.0), ("1", "3", 1.0), ("3", "4", 0.0), ("4", "5", 0.0)]
    r2_pairs = [("5", "6", 1.0), ("11", "12", 1.0), ("7", "8", 0.0), ("9", "10", 0.0)]

    st_seq = _seed_bayes_store(tmp_path / f"seq_{root_thr}", comp, s_json)
    st_one = _seed_bayes_store(tmp_path / f"one_{root_thr}", comp, s_json)
    try:
        for st in (st_seq, st_one):
            with st.get_sqlite_session() as s:
                v1 = s.get(ModelVersion, "v1")
                assert v1 is not None
                v1.threshold_weight = root_thr
                s.commit()

        # Act: sequential R1 then R2
        with st_seq.get_sqlite_session() as s:
            s.add(ReviewRound(id="rr1", label_set_id="ls_mr", model_in_version="v1", status="ready_to_retrain"))
            s.add_all([_lbl(f"s1_{i}", "ls_mr", u1, u2, sc, "mr_src") for i, (u1, u2, sc) in enumerate(r1_pairs)])
            s.commit()
        _run_job(
            st_seq,
            "j_id_1",
            "retrain_round",
            {"label_set_id": "ls_mr", "round_id": "rr1", "applied": True},
            tr_mod.run_retrain_round_job,
        )

        with st_seq.get_sqlite_session() as s:
            s.add(ReviewRound(id="rr2", label_set_id="ls_mr", model_in_version="v2", status="ready_to_retrain"))
            s.add_all([_lbl(f"s2_{i}", "ls_mr", u1, u2, sc, "mr_src") for i, (u1, u2, sc) in enumerate(r2_pairs)])
            s.commit()
        _run_job(
            st_seq,
            "j_id_2",
            "retrain_round",
            {"label_set_id": "ls_mr", "round_id": "rr2"},
            tr_mod.run_retrain_round_job,
        )

        # Act: single-batch R1 U R2
        with st_one.get_sqlite_session() as s:
            s.add_all(
                [_lbl(f"u_{i}", "ls_mr", u1, u2, sc, "mr_src") for i, (u1, u2, sc) in enumerate([*r1_pairs, *r2_pairs])]
            )
            s.commit()
        _run_job(st_one, "j_id_one", "retrain_round", {"label_set_id": "ls_mr"}, tr_mod.run_retrain_round_job)

        # Assert: exact m and threshold_weight equivalence + persisted pos/neg counts on completed round
        with st_seq.get_sqlite_session() as s_seq, st_one.get_sqlite_session() as s_one:
            v3 = s_seq.get(ModelVersion, "v3")
            v_single = s_one.get(ModelVersion, "v2")
            rr2 = s_seq.get(ReviewRound, "rr2")
            assert v3 is not None
            assert v_single is not None
            assert rr2 is not None
            m_seq = [
                float(lv["m_probability"])
                for lv in v3.settings_json["comparisons"][0]["comparison_levels"]
                if not lv.get("is_null_level")
            ]
            m_one = [
                float(lv["m_probability"])
                for lv in v_single.settings_json["comparisons"][0]["comparison_levels"]
                if not lv.get("is_null_level")
            ]
            assert m_seq == pytest.approx(m_one, abs=1e-9)
            assert v3.threshold_weight == pytest.approx(v_single.threshold_weight, abs=1e-9)
            assert isinstance(rr2.metrics_delta_json, dict)
            assert rr2.metrics_delta_json["positive_labels"] == 4
            assert rr2.metrics_delta_json["negative_labels"] == 4
    finally:
        st_seq.close()
        st_one.close()


def test_x1_holdout_quarantine_excludes_overlapping_pairs_from_retrain(t_store: ProjectStore) -> None:
    """Verify X1: _query_retrain_label_rows excludes pairs present in any non-aborted holdout round or holdout LabelSet."""
    # Arrange
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}),
                LabelSet(id="ls_hu", name="Human", kind="human"),
                LabelSet(id="ls_imp", name="Imported", kind="imported"),
                LabelSet(id="ls_ho", name="Holdout", kind="holdout"),
                LabelSet(id="ls_all_ho", name="AllBlocked", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ho_act",
                    label_set_id="ls_ho",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["src_main:::10:::src_main:::20"],
                    metrics_delta_json={"kind": "holdout_4band", "pair_band": {"main:::30:::main:::40": 2}},
                ),
                ReviewRound(
                    id="rr_ho_abt",
                    label_set_id="ls_ho",
                    model_in_version="v1",
                    status="aborted",
                    record_ids_json=["main:::50:::main:::60"],
                    metrics_delta_json={"kind": "holdout_4band", "pair_band": {"main:::50:::main:::60": 1}},
                ),
                # Direct holdout label (swapped orientation + src prefix)
                Label(
                    id="lh_1",
                    label_set_id="ls_ho",
                    uid_l="2",
                    src_l="main",
                    uid_r="1",
                    src_r="main",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="holdout",
                ),
                # Human/imported labels overlapping holdout set/round (must be excluded)
                Label(
                    id="l_ov_lbl",
                    label_set_id="ls_hu",
                    uid_l="1",
                    src_l="src_main",
                    uid_r="2",
                    src_r="src_main",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="uncertain",
                ),
                Label(
                    id="l_ov_rid",
                    label_set_id="ls_hu",
                    uid_l="20",
                    src_l="default",
                    uid_r="10",
                    src_r="default",
                    clerical_match_score=0.0,
                    reviewer="h",
                    queue_source="uncertain",
                ),
                Label(
                    id="l_ov_pb",
                    label_set_id="ls_imp",
                    uid_l="30",
                    src_l="main",
                    uid_r="40",
                    src_r="main",
                    clerical_match_score=1.0,
                    reviewer="i",
                    queue_source="imported",
                ),
                # Non-holdout + aborted-holdout-only labels (must be kept)
                Label(
                    id="l_keep_abt",
                    label_set_id="ls_hu",
                    uid_l="50",
                    src_l="main",
                    uid_r="60",
                    src_r="main",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="random",
                ),
                Label(
                    id="l_keep_ok",
                    label_set_id="ls_hu",
                    uid_l="70",
                    src_l="main",
                    uid_r="80",
                    src_r="main",
                    clerical_match_score=0.0,
                    reviewer="h",
                    queue_source="random",
                ),
                # Label set whose only label overlaps holdout -> must raise EMPTY_LABEL_SET
                Label(
                    id="l_only_ho",
                    label_set_id="ls_all_ho",
                    uid_l="1",
                    src_l="main",
                    uid_r="2",
                    src_r="main",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="uncertain",
                ),
            ]
        )
        s.commit()

    # Act & Assert
    with t_store.get_sqlite_session() as s:
        kept = tr_mod._query_retrain_label_rows(s, "ls_hu")
        assert {(r["unique_id_l"], r["unique_id_r"]) for r in kept} == {("50", "60"), ("70", "80")}
        with pytest.raises(FuseProblemError) as exc_info:
            tr_mod._query_retrain_label_rows(s, "ls_all_ho")
        assert exc_info.value.code == "EMPTY_LABEL_SET"


def test_x3_persist_holdout_sample_round_records_source_row_counts_fingerprint(t_store: ProjectStore) -> None:
    """Verify X3: persist_holdout_sample_round stores canonical lowercased source_row_counts alongside blocking_hash."""
    # Arrange
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_Alpha (unique_id INT, fn VARCHAR); INSERT INTO src_Alpha VALUES (1, 'Ada'), (2, 'Ada'), (3, 'Bob');"
    )
    con.execute(
        "CREATE TABLE blocked_x3 (unique_id_l INT, unique_id_r INT); INSERT INTO blocked_x3 VALUES (1, 2), (1, 3);"
    )
    con.execute(
        "CREATE TABLE scored_x3 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_x3 VALUES (1, 2, 5.0), (1, 3, -6.0);"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "src_Alpha"}, {"name": "Beta_Fallback", "row_count": 42}],
            "link_mode": "dedupe_only",
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="bh_x3_1234567890",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={},
                ),
                LabelSet(id="ls_ho_x3", name="HO X3", kind="holdout"),
            ]
        )
        s.commit()

    # Act
    rr, _res = tr_mod.persist_holdout_sample_round(
        con,
        t_store,
        label_set_id="ls_ho_x3",
        model_version="v1",
        blocked_src="blocked_x3",
        scored_src="scored_x3",
        n_per_band=5,
        seed=42,
        blocking_hash="bh_x3_1234567890",
    )

    # Assert
    assert isinstance(rr.metrics_delta_json, dict)
    assert rr.metrics_delta_json["blocking_hash"] == "bh_x3_1234567890"
    assert rr.metrics_delta_json["source_row_counts"] == {"alpha": 3, "beta_fallback": 42}


def test_holdout_quarantine_edge_cases_and_multisource_isolation(t_store: ProjectStore) -> None:
    """Kill boundary mutants in _canon_quarantine_pair, _extract_holdout_round_raw_pairs, and _collect_holdout_quarantine_pairs."""
    # Direct canonicalization boundary checks
    assert tr_mod._canon_quarantine_pair(None, "1", "", "2", "main") == ("main", "1", "main", "2")
    assert tr_mod._canon_quarantine_pair(None, "1", "", "2", None) == ("default", "1", "default", "2")
    assert tr_mod._canon_quarantine_pair("alpha", "1", "zeta", "2", "main") == ("alpha", "1", "zeta", "2")

    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}),
                LabelSet(id="ls_hu", name="Human", kind="human"),
                LabelSet(id="ls_alpha", name="Alpha", kind="alpha"),
                LabelSet(id="ls_ho", name="Holdout", kind="holdout"),
                LabelSet(id="ls_ho_def", name="HoldoutDefault", kind="holdout"),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_00_hu",
                    label_set_id="ls_hu",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["main:::209:::main:::210"],
                    metrics_delta_json={"kind": "al"},
                ),
                ReviewRound(
                    id="rr_01_alpha",
                    label_set_id="ls_alpha",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["main:::201:::main:::202"],
                    metrics_delta_json={},
                ),
                ReviewRound(
                    id="rr_02_ho_plain",
                    label_set_id="ls_ho",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["main:::203:::main:::204"],
                    metrics_delta_json={},
                ),
                ReviewRound(
                    id="rr_03_ho_paused",
                    label_set_id="ls_ho",
                    model_in_version="v1",
                    status="0_paused",
                    record_ids_json=["main:::205:::main:::206"],
                    metrics_delta_json={},
                ),
                ReviewRound(
                    id="rr_04_hu_4band",
                    label_set_id="ls_hu",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["main:::207:::main:::208"],
                    metrics_delta_json={"kind": "holdout_4band"},
                ),
                Label(
                    id="lh_empty_l",
                    label_set_id="ls_ho",
                    uid_l="301",
                    src_l="",
                    uid_r="302",
                    src_r="main",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="holdout",
                ),
                Label(
                    id="lh_empty_r",
                    label_set_id="ls_ho",
                    uid_l="303",
                    src_l="main",
                    uid_r="304",
                    src_r="",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="holdout",
                ),
                Label(
                    id="lu_alpha",
                    label_set_id="ls_hu",
                    uid_l="201",
                    src_l="main",
                    uid_r="202",
                    src_r="main",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="al",
                ),
                Label(
                    id="lu_plain",
                    label_set_id="ls_hu",
                    uid_l="203",
                    src_l="main",
                    uid_r="204",
                    src_r="main",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="al",
                ),
                Label(
                    id="lu_paused",
                    label_set_id="ls_hu",
                    uid_l="205",
                    src_l="main",
                    uid_r="206",
                    src_r="main",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="al",
                ),
                Label(
                    id="lu_4band",
                    label_set_id="ls_hu",
                    uid_l="207",
                    src_l="main",
                    uid_r="208",
                    src_r="main",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="al",
                ),
                Label(
                    id="lu_hu_keep",
                    label_set_id="ls_hu",
                    uid_l="209",
                    src_l="main",
                    uid_r="210",
                    src_r="main",
                    clerical_match_score=0.0,
                    reviewer="h",
                    queue_source="al",
                ),
                Label(
                    id="lu_emp_l",
                    label_set_id="ls_hu",
                    uid_l="301",
                    src_l="main",
                    uid_r="302",
                    src_r="main",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="al",
                ),
                Label(
                    id="lu_emp_r",
                    label_set_id="ls_hu",
                    uid_l="303",
                    src_l="main",
                    uid_r="304",
                    src_r="main",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="al",
                ),
                Label(
                    id="lu_keep",
                    label_set_id="ls_hu",
                    uid_l="401",
                    src_l="main",
                    uid_r="402",
                    src_r="main",
                    clerical_match_score=0.0,
                    reviewer="h",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

        kept = tr_mod._query_retrain_label_rows(s, "ls_hu")
        assert {(r["unique_id_l"], r["unique_id_r"]) for r in kept} == {("201", "202"), ("209", "210"), ("401", "402")}

        # Multi-source cand_rows forces only_src=None (len(non_def) > 1), while default-only yields only_src=None (len(non_def) == 0)
        q_multi, only_multi = tr_mod._collect_holdout_quarantine_pairs(
            s,
            [
                {"source_dataset_l": "", "source_dataset_r": "beta"},
                {"source_dataset_l": "gamma", "source_dataset_r": ""},
            ],
        )
        assert only_multi is None
        assert ("default", "301", "main", "302") in q_multi
        assert ("default", "304", "main", "303") in q_multi

    # Separate session with strictly default sources (len(non_def) == 0)
    with t_store.get_sqlite_session() as s:
        s.execute(text("DELETE FROM review_rounds"))
        s.execute(text("DELETE FROM labels"))
        s.add(
            Label(
                id="lh_def_only",
                label_set_id="ls_ho_def",
                uid_l="1",
                src_l="",
                uid_r="2",
                src_r="",
                clerical_match_score=1.0,
                reviewer="h",
                queue_source="holdout",
            )
        )
        s.commit()
        q_def, only_def = tr_mod._collect_holdout_quarantine_pairs(
            s, [{"source_dataset_l": "", "source_dataset_r": ""}]
        )
        assert only_def is None
        assert q_def == {("default", "1", "default", "2")}


def test_persist_completed_round_partial_counts_and_retrain_em_root_prior(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill mutants on partial pos_cnt/neg_cnt updates and EM-root eff_prior_thr propagation."""
    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_pcr", name="PCR", kind="human"))
        s.flush()
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=False,
                    threshold_weight=5.2,
                    settings_json={
                        "link_type": "dedupe_only",
                        "unique_id_column_name": "unique_id",
                        "comparisons": [_exact("fn")],
                        "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
                    },
                ),
                ModelVersion(
                    version="v2",
                    kind="labels",
                    parent_version="v1",
                    applied=True,
                    threshold_weight=-1.4,
                    settings_json={
                        "link_type": "dedupe_only",
                        "unique_id_column_name": "unique_id",
                        "comparisons": [_exact("fn")],
                        "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
                    },
                ),
                ReviewRound(
                    id="rr_pos_only",
                    label_set_id="ls_pcr",
                    model_in_version="v1",
                    status="in_progress",
                    metrics_delta_json=None,
                ),
                ReviewRound(
                    id="rr_neg_only",
                    label_set_id="ls_pcr",
                    model_in_version="v1",
                    status="in_progress",
                    metrics_delta_json={"keep": 7},
                ),
                ReviewRound(
                    id="rr_neither",
                    label_set_id="ls_pcr",
                    model_in_version="v1",
                    status="in_progress",
                    metrics_delta_json=None,
                ),
                ReviewRound(id="rr_em_root", label_set_id="ls_pcr", model_in_version="v2", status="in_progress"),
                Label(
                    id="lp1",
                    label_set_id="ls_pcr",
                    uid_l="1",
                    src_l="pcr",
                    uid_r="2",
                    src_r="pcr",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

    tr_mod._persist_completed_round(t_store, "rr_pos_only", "v2", 1, 0.1, pos_cnt=3, neg_cnt=None)
    tr_mod._persist_completed_round(t_store, "rr_neg_only", "v2", 1, 0.1, pos_cnt=None, neg_cnt=2)
    tr_mod._persist_completed_round(t_store, "rr_neither", "v2", 0, 0.0, pos_cnt=None, neg_cnt=None)
    with t_store.get_sqlite_session() as s:
        r_pos = s.get(ReviewRound, "rr_pos_only")
        r_neg = s.get(ReviewRound, "rr_neg_only")
        r_none = s.get(ReviewRound, "rr_neither")
        assert r_pos is not None
        assert r_pos.metrics_delta_json == {"positive_labels": 3}
        assert r_neg is not None
        assert r_neg.metrics_delta_json == {"keep": 7, "negative_labels": 2}
        assert r_none is not None
        assert r_none.metrics_delta_json is None

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_pcr (unique_id INT, fn VARCHAR); INSERT INTO src_pcr VALUES (1, 'Ada'), (2, 'Ada');")
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "pcr"}],
            "link_mode": "dedupe_only",
            "blocking": ['l."fn" = r."fn"'],
            "comparisons": [_exact("fn")],
        }
    )
    seen_prior_thr: list[float] = []

    def _spy_eval(
        _ctx: Any,
        _lnk: Any,
        _ltbl: str,
        _lcnt: int,
        _pc: int,
        _nc: int,
        prior_thr: float,
        _saved: dict[str, Any],
        _ckpt: Path,
        **_kw: Any,
    ) -> tuple[dict[str, float], float]:
        seen_prior_thr.append(prior_thr)
        return {"f1": 1.0, "precision": 1.0, "recall": 1.0}, prior_thr

    monkeypatch.setattr(tr_mod, "_retrain_evaluate_thresholds_stage", _spy_eval)
    _run_job(
        t_store,
        "j_em_root_thr",
        "retrain_round",
        {"label_set_id": "ls_pcr", "round_id": "rr_em_root"},
        tr_mod.run_retrain_round_job,
    )
    assert seen_prior_thr == [pytest.approx(5.2)]


def test_fallback_cfg_source_count_and_compute_source_row_counts(t_store: ProjectStore) -> None:
    """Kill boundary mutants in _fallback_cfg_source_count and _compute_source_row_counts."""
    assert tr_mod._fallback_cfg_source_count({"row_count": 0}, "a", None) == 0
    assert tr_mod._fallback_cfg_source_count({"row_count": -1}, "a", None) is None
    assert tr_mod._fallback_cfg_source_count({"row_count": True}, "a", None) is None
    assert tr_mod._fallback_cfg_source_count({"row_count": "bad"}, "a", None) is None

    def _gc_zero(name: str) -> int | None:
        if not name:
            raise AssertionError("empty candidate passed to get_count")
        return {"norm_alpha": 0, "src_alpha": 9, "alpha": 8}.get(name)

    def _gc_fallback(name: str) -> int | None:
        return {"tbl_a": -2, "norm_alpha": None, "src_alpha": 5}.get(name)

    assert tr_mod._fallback_cfg_source_count({"table": ""}, "alpha", _gc_zero) == 0
    assert tr_mod._fallback_cfg_source_count({"table": "tbl_a"}, "alpha", _gc_fallback) == 5

    con = t_store.get_duckdb_connection()
    cfg = {"sources": ["not_a_mapping", {"table": "tbl_only", "row_count": 13}]}
    assert tr_mod._compute_source_row_counts(con, t_store, cfg, {}) == {"tbl_only": 13}


def test_holdout_quarantine_and_seen_pairs_strip_source_prefixes_and_parse_tokens(t_store: ProjectStore) -> None:
    """Verify P2-A4-01 and PA1-A4-04 strip <src>:/src_<src>:/norm_src_<src>:/default: prefixes across quarantine and seen_pairs."""
    cfg = {"sources": [{"name": "alpha"}, {"name": "beta"}], "link_mode": "link_and_dedupe"}
    t_store.write_config(cfg)
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=True, settings_json={"comparisons": []}),
                LabelSet(id="ls_ho_q", name="HoldoutQ", kind="holdout"),
                LabelSet(id="ls_hu_q", name="HumanQ", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ho_q",
                    label_set_id="ls_ho_q",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["src_alpha:1:::src_beta:2", "norm_src_alpha:3:::src_alpha:4"],
                ),
                Label(
                    id="lh_q1",
                    label_set_id="ls_hu_q",
                    uid_l="alpha:1",
                    src_l="alpha",
                    uid_r="beta:2",
                    src_r="beta",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="lh_q2",
                    label_set_id="ls_hu_q",
                    uid_l="norm_src_alpha:3",
                    src_l="alpha",
                    uid_r="4",
                    src_r="alpha",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="lh_keep",
                    label_set_id="ls_hu_q",
                    uid_l="src_alpha:9",
                    src_l="alpha",
                    uid_r="src_beta:10",
                    src_r="beta",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

    with t_store.get_sqlite_session() as s:
        rows = tr_mod._query_retrain_label_rows(s, "ls_hu_q")
    assert len(rows) == 1
    assert (rows[0]["unique_id_l"], rows[0]["unique_id_r"]) == ("src_alpha:9", "src_beta:10")

    seen = set(tr_mod._collect_non_holdout_seen_pairs(t_store, "alpha"))
    assert ("alpha", "9", "beta", "10") in seen
    assert ("alpha", "1", "beta", "2") in seen
    assert ("alpha", "3", "alpha", "4") in seen

    ks = tr_mod.known_token_sources(cfg, {"alpha": "src_alpha"})
    assert tr_mod.parse_review_pair_token("src_alpha:::11:::norm_src_beta:::22", "alpha", ks) == (
        "src_alpha",
        "11",
        "norm_src_beta",
        "22",
    )
    assert tr_mod.parse_review_pair_token("alpha:11:beta:22", "alpha", ks) == ("alpha", "11", "beta", "22")
    assert tr_mod.parse_review_pair_token("alpha:11:99", "alpha", ks) is None
    assert tr_mod.parse_review_pair_token("   ", "alpha", ks) is None


def test_retrain_label_alignment_handles_norm_src_prefix_variants(t_store: ProjectStore) -> None:
    """Verify PA3-A4-01 delegates _strip_src_prefix to canonical_source_name so norm_src_<name> tables align with all label variants."""
    assert tr_mod._strip_src_prefix("NORM_SRC_People") == "People"
    assert tr_mod._strip_src_prefix("norm_people") == "people"
    assert tr_mod._strip_src_prefix("src_people") == "people"

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE norm_src_people (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO norm_src_people VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Smith'), (3, 'Bob', 'Jones'), (4, 'Cara', 'Jones');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "people", "table": "norm_src_people"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={
                        "link_type": "dedupe_only",
                        "unique_id_column_name": "unique_id",
                        "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
                        "comparisons": [_exact("sn"), _exact("fn")],
                    },
                ),
                LabelSet(id="ls_norm_src", name="NormSrcLS", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    id="lns1",
                    label_set_id="ls_norm_src",
                    uid_l="norm_src_people:1",
                    src_l="NORM_SRC_PEOPLE",
                    uid_r="src_people:2",
                    src_r="src_people",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="lns2",
                    label_set_id="ls_norm_src",
                    uid_l="3",
                    src_l="people",
                    uid_r="4",
                    src_r="norm_people",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

    _run_job(t_store, "j_rt_norm_src", "retrain_round", {"label_set_id": "ls_norm_src"}, tr_mod.run_retrain_round_job)
    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        assert mv2.label_count == 2


def test_holdout_quarantine_catches_default_source_labels_with_prefixed_uids_and_default_only_single_source(
    tmp_path: Path,
) -> None:
    """Verify W2-R3 fix: src='default' labels with '<src>:<id>' UIDs hit multi-source holdout quarantine while default-only single-source quarantine still works."""
    with ProjectStore(tmp_path / "ms_def_q") as ms_store:
        ms_store.initialize_layout("MultiSourceDefaultQuarantine")
        ms_store.write_config({"sources": [{"name": "alpha"}, {"name": "beta"}], "link_mode": "link_and_dedupe"})
        with ms_store.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(version="v1", kind="em", applied=True, settings_json={"comparisons": []}),
                    LabelSet(id="ls_ho_def", name="HoldoutDef", kind="holdout"),
                    LabelSet(id="ls_hu_def", name="HumanDef", kind="human"),
                ]
            )
            s.flush()
            s.add_all(
                [
                    ReviewRound(
                        id="rr_ho_def",
                        label_set_id="ls_ho_def",
                        model_in_version="v1",
                        status="completed",
                        record_ids_json=["src_alpha:1:::src_beta:2"],
                    ),
                    Label(
                        id="ld_leak",
                        label_set_id="ls_hu_def",
                        uid_l="alpha:1",
                        src_l="default",
                        uid_r="beta:2",
                        src_r="default",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="import",
                    ),
                    Label(
                        id="ld_safe",
                        label_set_id="ls_hu_def",
                        uid_l="alpha:7",
                        src_l="default",
                        uid_r="beta:8",
                        src_r="default",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="import",
                    ),
                ]
            )
            s.commit()

        with ms_store.get_sqlite_session() as s:
            kept = tr_mod._query_retrain_label_rows(s, "ls_hu_def")
        assert [(r["source_dataset_l"], r["unique_id_l"], r["source_dataset_r"], r["unique_id_r"]) for r in kept] == [
            ("default", "alpha:7", "default", "beta:8")
        ]

    with ProjectStore(tmp_path / "ss_def_q") as ss_store:
        ss_store.initialize_layout("SingleSourceDefaultOnlyQuarantine")
        ss_store.write_config({})
        with ss_store.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(version="v1", kind="em", applied=True, settings_json={"comparisons": []}),
                    LabelSet(id="ls_ho_ss", name="HoldoutSS", kind="holdout"),
                    LabelSet(id="ls_hu_ss", name="HumanSS", kind="human"),
                ]
            )
            s.flush()
            s.add_all(
                [
                    ReviewRound(
                        id="rr_ho_ss",
                        label_set_id="ls_ho_ss",
                        model_in_version="v1",
                        status="completed",
                        record_ids_json=["10:::20"],
                    ),
                    Label(
                        id="lss_q",
                        label_set_id="ls_hu_ss",
                        uid_l="10",
                        src_l="default",
                        uid_r="20",
                        src_r="default",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="lss_ok",
                        label_set_id="ls_hu_ss",
                        uid_l="10",
                        src_l="default",
                        uid_r="30",
                        src_r="default",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                ]
            )
            s.commit()

        with ss_store.get_sqlite_session() as s:
            quarantined_ss, only_src_ss = tr_mod._collect_holdout_quarantine_pairs(
                s, [{"source_dataset_l": "default", "source_dataset_r": "default"}]
            )
            kept_ss = tr_mod._query_retrain_label_rows(s, "ls_hu_ss")
        assert only_src_ss is None
        assert quarantined_ss == {("default", "10", "default", "20")}
        assert [
            (r["source_dataset_l"], r["unique_id_l"], r["source_dataset_r"], r["unique_id_r"]) for r in kept_ss
        ] == [("default", "10", "default", "30")]


def test_holdout_quarantine_uses_configured_sources_for_only_src_in_single_and_multisource(tmp_path: Path) -> None:
    """Verify W2-R3b fix: configured single-source sets only_src='alpha' while two-source link_and_dedupe keeps only_src=None."""
    with ProjectStore(tmp_path / "case_a_ss_cfg") as ca_store:
        ca_store.initialize_layout("CaseASingleSourceCfg")
        ca_store.write_config({"sources": [{"name": "alpha"}], "link_mode": "dedupe_only"})
        with ca_store.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(version="v1", kind="em", applied=True, settings_json={"comparisons": []}),
                    LabelSet(id="ls_ho_ca", name="HoldoutCA", kind="holdout"),
                    LabelSet(id="ls_hu_ca", name="HumanCA", kind="human"),
                ]
            )
            s.flush()
            s.add_all(
                [
                    ReviewRound(
                        id="rr_ho_ca",
                        label_set_id="ls_ho_ca",
                        model_in_version="v1",
                        status="completed",
                        record_ids_json=["10:::20"],
                    ),
                    Label(
                        id="lca_leak",
                        label_set_id="ls_hu_ca",
                        uid_l="alpha:10",
                        src_l="default",
                        uid_r="alpha:20",
                        src_r="default",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="import",
                    ),
                    Label(
                        id="lca_keep",
                        label_set_id="ls_hu_ca",
                        uid_l="alpha:10",
                        src_l="default",
                        uid_r="alpha:30",
                        src_r="default",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="import",
                    ),
                ]
            )
            s.commit()

        with ca_store.get_sqlite_session() as s:
            q_ca, only_ca = tr_mod._collect_holdout_quarantine_pairs(
                s, [{"source_dataset_l": "default", "source_dataset_r": "default"}]
            )
            kept_ca = tr_mod._query_retrain_label_rows(s, "ls_hu_ca")
        assert only_ca == "alpha"
        assert q_ca == {("alpha", "10", "alpha", "20")}
        assert [
            (r["source_dataset_l"], r["unique_id_l"], r["source_dataset_r"], r["unique_id_r"]) for r in kept_ca
        ] == [("default", "alpha:10", "default", "alpha:30")]

    with ProjectStore(tmp_path / "case_b_ms_cfg") as cb_store:
        cb_store.initialize_layout("CaseBMultiSourceCfg")
        cb_store.write_config({"sources": [{"name": "alpha"}, {"name": "beta"}], "link_mode": "link_and_dedupe"})
        with cb_store.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(version="v1", kind="em", applied=True, settings_json={"comparisons": []}),
                    LabelSet(id="ls_ho_cb", name="HoldoutCB", kind="holdout"),
                    LabelSet(id="ls_hu_cb", name="HumanCB", kind="human"),
                    LabelSet(id="ls_im_cb", name="ImportedCB", kind="imported"),
                ]
            )
            s.flush()
            s.add_all(
                [
                    Label(
                        id="lcb_ho",
                        label_set_id="ls_ho_cb",
                        uid_l="alpha:1",
                        src_l="default",
                        uid_r="beta:2",
                        src_r="default",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="holdout",
                    ),
                    Label(
                        id="lcb_intra",
                        label_set_id="ls_hu_cb",
                        uid_l="5",
                        src_l="alpha",
                        uid_r="6",
                        src_r="alpha",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="lcb_imp",
                        label_set_id="ls_im_cb",
                        uid_l="src_alpha:1",
                        src_l="default",
                        uid_r="src_beta:2",
                        src_r="default",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="import",
                    ),
                ]
            )
            s.commit()

        with cb_store.get_sqlite_session() as s:
            q_cb, only_cb = tr_mod._collect_holdout_quarantine_pairs(
                s,
                [
                    {"source_dataset_l": "alpha", "source_dataset_r": "alpha"},
                    {"source_dataset_l": "default", "source_dataset_r": "default"},
                ],
            )
            kept_cb = tr_mod._query_retrain_label_rows(s, "ls_hu_cb")
        assert only_cb is None
        assert q_cb == {("alpha", "1", "beta", "2")}
        assert [
            (r["source_dataset_l"], r["unique_id_l"], r["source_dataset_r"], r["unique_id_r"]) for r in kept_cb
        ] == [("alpha", "5", "alpha", "6")]


def test_f102_retrain_ckpt_missing_recomputes_without_mislinking_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-102: deleting retrain_ckpt invalidates checkpoints so resume recomputes instead of mislinking model_out_version to parent."""
    import json

    from fused_engine.storage.models import ReviewRound

    proj_dir = tmp_path / "f102_retrain"
    params = {"kind": "retrain_round", "label_set_id": "ls_f102", "round_id": "rr_f102"}
    with ProjectStore(proj_dir) as st:
        st.initialize_layout("F102Retrain")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE src_rp (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_rp VALUES (1,'Ada','Smith'),(2,'Ada','Smith'),(3,'Bob','Jones'),(4,'Cam','Lee')"
        )
        con.execute(f"COPY src_rp TO '{(st.sources_dir / 'src_rp.parquet').as_posix()}' (FORMAT PARQUET)")
        v1_settings = {
            "link_type": "dedupe_only",
            "unique_id_column_name": "unique_id",
            "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
        st.write_config(
            {
                **st.read_config(),
                "sources": [{"name": "rp"}],
                "link_mode": "dedupe_only",
                "blocking": ["l.sn = r.sn"],
                "comparisons": [_exact("sn"), _exact("fn")],
            }
        )
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(
                        version="v1",
                        kind="em",
                        blocking_hash="h1",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json=v1_settings,
                    ),
                    LabelSet(id="ls_f102", name="LS", kind="human"),
                ]
            )
            s.flush()
            s.add_all(
                [
                    _lbl("lf1", "ls_f102", "1", "2", 1.0),
                    _lbl("lf2", "ls_f102", "3", "4", 0.0),
                    ReviewRound(id="rr_f102", label_set_id="ls_f102", model_in_version="v1", status="in_progress"),
                    Job(id="j_f102_rt", kind="retrain_round", status="running", params_json=params),
                ]
            )
            s.commit()

        # Pause after estimate_m and evaluate_thresholds (before save_model), then delete checkpoint file
        orig_save = tr_mod.save_model_version
        monkeypatch.setattr(tr_mod, "save_model_version", _raiser(JobCancelledException("stop_before_save")))
        with pytest.raises(JobCancelledException, match="stop_before_save"):
            tr_mod.run_retrain_round_job(JobContext("j_f102_rt", "retrain_round", params, st, threading.Event()))
        ckpt_file = st.cache_dir / "checkpoints" / "retrain_ckpt_j_f102_rt.json"
        assert ckpt_file.is_file()
        assert json.loads(ckpt_file.read_text(encoding="utf-8")).get("thresholds_evaluated") is True
        ckpt_file.unlink()

        # Resume must re-run BOTH estimate_m and evaluate_thresholds and link ReviewRound.model_out_version to v2
        monkeypatch.setattr(tr_mod, "save_model_version", orig_save)
        counts = {"est": 0, "eval": 0}
        orig_est = tr_mod.estimate_m_from_pairwise_labels
        orig_eval_lbl = splink_training.evaluate_thresholds_from_labels

        def _spy_est(*a: Any, **kw: Any) -> Any:
            counts["est"] += 1
            return orig_est(*a, **kw)

        def _spy_eval_lbl(*a: Any, **kw: Any) -> Any:
            counts["eval"] += 1
            return orig_eval_lbl(*a, **kw)

        monkeypatch.setattr(tr_mod, "estimate_m_from_pairwise_labels", _spy_est)
        monkeypatch.setattr(splink_training, "evaluate_thresholds_from_labels", _spy_eval_lbl)
        tr_mod.run_retrain_round_job(JobContext("j_f102_rt", "retrain_round", params, st, threading.Event()))
        assert counts["est"] == 1
        assert counts["eval"] >= 2  # baseline_f1 + evaluate_thresholds stage both ran
        with st.get_sqlite_session() as s:
            rr = s.get(ReviewRound, "rr_f102")
            assert rr is not None
            assert rr.status == "completed"
            assert rr.model_out_version == "v2"


def _build_monotone_truth_recs(scores_pos: list[float], scores_neg: list[float]) -> list[dict[str, float]]:
    grid = sorted({round(s, 1) for s in (*scores_pos, *scores_neg)})
    p_tot, n_tot = float(len(scores_pos)), float(len(scores_neg))
    recs: list[dict[str, float]] = []
    for thr in grid:
        tp = float(sum(1 for s in scores_pos if s >= thr))
        fp = float(sum(1 for s in scores_neg if s >= thr))
        tn = n_tot - fp
        fn = p_tot - tp
        prec = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
        rec = tp / p_tot if p_tot > 0.0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        acc = (tp + tn) / (p_tot + n_tot)
        recs.append(
            {
                "truth_threshold": thr,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "p": p_tot,
                "n": n_tot,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "f0_5": f1,
                "f2": f1,
                "phi": 0.0,
                "accuracy": acc,
            }
        )
    return recs


def test_retrain_threshold_shrinkage_hypothesis_invariants() -> None:
    """Wave 2 Hypothesis: retrain threshold shrinkage is monotone in n, converges at n>=50, and preserves tp>0."""
    from hypothesis import given
    from hypothesis import settings as hyp_settings
    from hypothesis import strategies as st

    import fused_engine.training.retrain_thresholds as rt_mod

    @hyp_settings(max_examples=capped_examples(50), deadline=None)
    @given(
        scores_pos=st.lists(
            st.floats(min_value=-4.0, max_value=10.0, allow_nan=False, allow_infinity=False), min_size=3, max_size=12
        ),
        scores_neg=st.lists(
            st.floats(min_value=-10.0, max_value=4.0, allow_nan=False, allow_infinity=False), min_size=3, max_size=12
        ),
        anchor_thr=st.floats(min_value=-8.0, max_value=8.0, allow_nan=False, allow_infinity=False),
        n1=st.integers(min_value=4, max_value=40),
        delta_n=st.integers(min_value=2, max_value=30),
    )
    def _prop(scores_pos: list[float], scores_neg: list[float], anchor_thr: float, n1: int, delta_n: int) -> None:
        recs = _build_monotone_truth_recs(scores_pos, scores_neg)
        best = max(recs, key=lambda r: (r["f1"], r["accuracy"], r["truth_threshold"]))
        raw_thr = best["truth_threshold"]
        p1, g1 = n1 // 2, n1 - n1 // 2
        n2 = n1 + delta_n
        p2, g2 = n2 // 2, n2 - n2 // 2
        _, thr1 = rt_mod._select_retrain_threshold_metrics(
            recs, p1, g1, anchor_thr, anchor_thr, {}, anchor_thr=anchor_thr
        )
        _, thr2 = rt_mod._select_retrain_threshold_metrics(
            recs, p2, g2, anchor_thr, anchor_thr, {}, anchor_thr=anchor_thr
        )
        _, thr50 = rt_mod._select_retrain_threshold_metrics(
            recs, 25, 25, anchor_thr, anchor_thr, {}, anchor_thr=anchor_thr
        )
        exp_50 = rt_mod._clamp_shrunk_threshold(recs, raw_thr, round(raw_thr, 1)) if best["f1"] > 0.0 else anchor_thr
        assert thr50 == pytest.approx(exp_50, abs=1e-9)
        assert abs(thr2 - exp_50) <= abs(thr1 - exp_50) + 0.1 + 1e-9
        if best["f1"] > 0.0:
            for thr_v in (thr1, thr2, thr50):
                chosen = rt_mod._rec_at_threshold(recs, thr_v)
                assert float(chosen.get("tp", 0.0)) > 0.0

    _prop()


def test_pr43_38_minority_shrinkage_default_anchor_and_oof_thresholds(t_store: ProjectStore) -> None:
    """PR43-38: minority-class shrinkage prevents pos=2/neg=48 jump, default 2.4 EM root anchors shrinkage, and OOF avoids in-sample leakage."""
    import fused_engine.training.retrain_thresholds as rt_mod
    from fused_engine.splink_layer.em import build_oof_scored_labels_table
    from fused_engine.splink_layer.predict import create_splink_linker

    # Imbalanced pos=2, neg=48 must give w_shr = 2/25 = 0.08 (not 1.0 -> 12.0)
    recs = [
        {
            "truth_threshold": 2.0,
            "tp": 2.0,
            "fp": 20.0,
            "tn": 28.0,
            "fn": 0.0,
            "p": 2.0,
            "n": 48.0,
            "f1": 0.16,
            "accuracy": 0.6,
        },
        {
            "truth_threshold": 12.0,
            "tp": 2.0,
            "fp": 0.0,
            "tn": 48.0,
            "fn": 0.0,
            "p": 2.0,
            "n": 48.0,
            "f1": 1.0,
            "accuracy": 1.0,
        },
    ]
    _, thr_imb = rt_mod._select_retrain_threshold_metrics(
        recs, pos_cnt=2, neg_cnt=48, parent_thr=2.0, thr_w=2.0, saved={}, anchor_thr=2.0
    )
    assert thr_imb == pytest.approx(2.8, abs=1e-9)

    # Default 2.4 EM root returns anchor_thr = 2.4 (not None)
    with t_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", threshold_weight=2.4, label_count=0, settings_json={}))
        s.commit()
    assert tr_mod._resolve_parent_threshold_anchor(t_store, "v1") == pytest.approx(2.4)

    # Out-of-fold scoring table covers all labeled pairs without mutating prior_linker
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE oof_src (unique_id INT, fn VARCHAR, sn VARCHAR)")
    con.executemany(
        "INSERT INTO oof_src VALUES (?, ?, ?)",
        [
            (1, "Ada", "Lovelace"),
            (2, "Ada", "Lovelace"),
            (3, "Bob", "Smith"),
            (4, "Bob", "Smith"),
            (5, "Cat", "Jones"),
            (6, "Dan", "Brown"),
        ],
    )
    con.execute(
        "CREATE TABLE oof_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE, queue_source VARCHAR)"
    )
    con.executemany(
        "INSERT INTO oof_lbl VALUES (?, ?, ?, ?)",
        [(1, 2, 1.0, "random"), (3, 4, 1.0, "random"), (1, 5, 0.0, "random"), (3, 6, 0.0, "random")],
    )
    prior_lnk = create_splink_linker(
        con,
        "oof_src",
        {
            "link_type": "dedupe_only",
            "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
            "comparisons": [_exact("fn"), _exact("sn")],
        },
        validate_settings=False,
    )
    before_s = prior_lnk.misc.save_model_to_json()
    oof = build_oof_scored_labels_table(prior_lnk, "oof_lbl", n_folds=2)
    assert oof is not None
    con_oof, oof_tbl = oof
    try:
        cnt = con_oof.execute(f'SELECT COUNT(*) FROM "{oof_tbl}"').fetchone()
        assert cnt is not None
        assert cnt[0] == 4
        assert prior_lnk.misc.save_model_to_json() == before_s
    finally:
        con_oof.execute(f'DROP TABLE IF EXISTS "{oof_tbl}"')


def test_pr43_41_87_soft_scores_undecided_reversed_dedup_and_nan_guard(t_store: ProjectStore) -> None:
    """PR43-41 & PR43-87: undecided None does not drop reversed decided pairs, NaN does not inflate decided_cnt, and soft >=0.5/<0.5 works."""
    import fused_engine.training.label_prep as lp_mod

    def _norm(u: Any, s: Any) -> tuple[str, str]:
        return (str(u), str(s or "default"))

    rows: list[dict[str, Any]] = [
        {
            "unique_id_l": "1",
            "source_dataset_l": "a",
            "unique_id_r": "2",
            "source_dataset_r": "b",
            "clerical_match_score": None,
        },
        {
            "unique_id_l": "2",
            "source_dataset_l": "b",
            "unique_id_r": "1",
            "source_dataset_r": "a",
            "clerical_match_score": 1.0,
        },
        {
            "unique_id_l": "3",
            "source_dataset_l": "a",
            "unique_id_r": "4",
            "source_dataset_r": "b",
            "clerical_match_score": float("nan"),
        },
        {
            "unique_id_l": "4",
            "source_dataset_l": "b",
            "unique_id_r": "3",
            "source_dataset_r": "a",
            "clerical_match_score": 0.2,
        },
        {
            "unique_id_l": "5",
            "source_dataset_l": "a",
            "unique_id_r": "6",
            "source_dataset_r": "b",
            "clerical_match_score": -1.0,
            "_prio": 1,
        },
        {
            "unique_id_l": "6",
            "source_dataset_l": "b",
            "unique_id_r": "5",
            "source_dataset_r": "a",
            "clerical_match_score": 1.0,
            "_prio": 1,
        },
        {
            "unique_id_l": "7",
            "source_dataset_l": "a",
            "unique_id_r": "8",
            "source_dataset_r": "b",
            "clerical_match_score": 2.0,
        },
        {
            "unique_id_l": "8",
            "source_dataset_l": "b",
            "unique_id_r": "7",
            "source_dataset_r": "a",
            "clerical_match_score": 0.8,
        },
        {
            "unique_id_l": "9",
            "source_dataset_l": "a",
            "unique_id_r": "10",
            "source_dataset_r": "b",
            "clerical_match_score": -1.0,
            "_prio": 0,
        },
        {
            "unique_id_l": "10",
            "source_dataset_l": "b",
            "unique_id_r": "9",
            "source_dataset_r": "a",
            "clerical_match_score": 1.0,
            "_prio": 1,
        },
    ]
    deduped = lp_mod._dedup_canonical_label_rows(rows, _norm)
    assert [(r["unique_id_l"], r["unique_id_r"], r["clerical_match_score"]) for r in deduped] == [
        ("1", "2", 1.0),
        ("3", "4", 0.2),
        ("5", "6", 1.0),
        ("7", "8", 0.8),
    ]

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE pr43_87_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE)")
    con.execute(
        "INSERT INTO pr43_87_lbl VALUES (1, 2, 0.8), (2, 3, 0.2), (3, 4, CAST('nan' AS DOUBLE)), (4, 5, CAST('inf' AS DOUBLE)), (5, 6, NULL)"
    )
    assert tr_mod._count_registered_labels(con, "pr43_87_lbl", "ls_87") == (1, 1, 2)


def test_retrain_oof_anchor_none_shrinkage_cap_and_dedup_bounds(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _dedup_canonical_label_rows (-0.5 & prio=0), _resolve_parent_threshold_anchor None guards, _retrain_estimate_m_stage fallback, and min(1.0, ...) shrinkage cap."""
    import fused_engine.training.label_prep as lp_mod
    import fused_engine.training.retrain_thresholds as rt_thr

    ded = lp_mod._dedup_canonical_label_rows(
        [
            {
                "unique_id_l": "1",
                "source_dataset_l": "s",
                "unique_id_r": "2",
                "source_dataset_r": "s",
                "clerical_match_score": 1.5,
                "_prio": 0,
            },
            {
                "unique_id_l": "1",
                "source_dataset_l": "s",
                "unique_id_r": "3",
                "source_dataset_r": "s",
                "clerical_match_score": -0.5,
                "_prio": 0,
            },
            {
                "unique_id_l": "1",
                "source_dataset_l": "s",
                "unique_id_r": "4",
                "source_dataset_r": "s",
                "clerical_match_score": -1.0,
                "_prio": 0,
            },
            {
                "unique_id_l": "1",
                "source_dataset_l": "s",
                "unique_id_r": "4",
                "source_dataset_r": "s",
                "clerical_match_score": 1.0,
                "_prio": 1,
            },
            {
                "unique_id_l": "1",
                "source_dataset_l": "s",
                "unique_id_r": "4",
                "source_dataset_r": "s",
                "clerical_match_score": 0.0,
                "_prio": 0,
            },
        ],
        lambda u, s: (str(u), str(s)),
    )
    assert [(r["unique_id_l"], r["unique_id_r"], r["clerical_match_score"]) for r in ded] == [("1", "4", 0.0)]

    with t_store.get_sqlite_session() as s:
        s.add(Job(id="j_m_ret", kind="retrain_round", status="running", params_json={}))
        s.commit()
    assert tr_mod._resolve_parent_threshold_anchor(t_store, "v_no_exist") is None
    with monkeypatch.context() as mp:
        import fused_engine.training.retrain as rt_mod

        mp.setattr(rt_mod, "_find_em_root", lambda *_a: SimpleNamespace(threshold_weight=None))
        assert tr_mod._resolve_parent_threshold_anchor(t_store, "v_any") is None

    lnk_fake = SimpleNamespace(_settings_obj=SimpleNamespace(as_dict=lambda: {"link_type": "dedupe_only"}))
    monkeypatch.setattr(tr_mod, "estimate_m_from_pairwise_labels", lambda *_a, **_kw: None)
    ctx_m = JobContext("j_m_ret", "retrain_round", {}, t_store, threading.Event())
    ret_lnk = tr_mod._retrain_estimate_m_stage(
        ctx_m, lnk_fake, "lbls", 2, True, "v_no_thr", 1.0, {}, tmp_path / "m_ret.json", baseline_fn=None
    )
    assert ret_lnk is lnk_fake

    recs_cap = [
        {"truth_threshold": -1.0, "tp": 2.0, "tn": 1.0, "f1": 0.6, "accuracy": 0.75},
        {"truth_threshold": 0.0, "tp": 2.0, "tn": 2.0, "f1": 1.0, "accuracy": 1.0},
        {"truth_threshold": 2.0, "tp": 1.0, "tn": 2.0, "f1": 0.6, "accuracy": 0.75},
    ]
    _, thr_capped = rt_thr._select_retrain_threshold_metrics(
        recs_cap, pos_cnt=30, neg_cnt=30, parent_thr=2.0, thr_w=2.0, saved={}, anchor_thr=2.0
    )
    assert thr_capped == pytest.approx(0.0)


def _seed_oof_retrain_fixture(con: duckdb.DuckDBPyConnection) -> tuple[dict[str, Any], dict[str, Any]]:
    con.execute(
        "CREATE TABLE src_oof (unique_id INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_oof VALUES "
        "(1,'ada','smith'),(2,'ada','smith'),(3,'ada','jones'),(4,'ada','jones'),"
        "(5,'ada','brown'),(6,'ada','brown'),(7,'ada','clark'),(8,'ada','clark'),"
        "(9,'bob','smith'),(10,'bob','jones'),(11,'bob','brown'),(12,'bob','clark');"
    )
    con.execute(
        "CREATE TABLE lbl_oof (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
        "INSERT INTO lbl_oof VALUES "
        "(1,2,1.0),(3,4,1.0),(5,6,1.0),(7,8,1.0),(1,3,1.0),(5,7,1.0),(1,9,0.0),(3,10,0.0);"
    )
    comp_fn = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {
                "sql_condition": '"fn_l" = "fn_r"',
                "m_probability": 0.7,
                "u_probability": 0.1,
                "tf_adjustment_column": "fn",
            },
            {"sql_condition": "ELSE", "m_probability": 0.3, "u_probability": 0.9},
        ],
    }
    s_oof = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.1,
        "comparisons": [comp_fn, _exact("sn")],
        "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"', 'l."sn" = r."sn"'],
    }
    return comp_fn, s_oof


def test_retrain_oof_evaluate_recs_boundaries(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _evaluate_retrain_recs OOF vs fallback boundaries."""
    import fused_engine.splink_layer.em as em_mod
    import fused_engine.splink_layer.evaluation.truth_space as ts_mod
    import fused_engine.training.retrain_thresholds as rt_thr
    from fused_engine.splink_layer.predict import create_splink_linker

    con = t_store.get_duckdb_connection()
    _, s_oof = _seed_oof_retrain_fixture(con)
    prior_lnk = create_splink_linker(con, {"oof": "src_oof"}, s_oof, tmp_path / "prior_oof", validate_settings=False)

    oof_calls: list[dict[str, Any]] = []
    ts_calls: list[dict[str, Any]] = []
    eval_calls: list[dict[str, Any]] = []
    orig_oof = em_mod.build_oof_scored_labels_table
    orig_ts = ts_mod.compute_splink_truth_space_from_scored
    orig_ev = splink_training.evaluate_thresholds_from_labels

    def _spy_oof(*a: Any, **kw: Any) -> Any:
        oof_calls.append(dict(kw))
        return orig_oof(*a, **kw)

    def _spy_ts(*a: Any, **kw: Any) -> Any:
        ts_calls.append(dict(kw))
        return orig_ts(*a, **kw)

    def _spy_ev(*a: Any, **kw: Any) -> Any:
        eval_calls.append(dict(kw))
        return orig_ev(*a, **kw)

    _spy_ev.__module__ = orig_ev.__module__

    with monkeypatch.context() as mp:
        mp.setattr(rt_thr, "build_oof_scored_labels_table", _spy_oof)
        mp.setattr(splink_training, "compute_splink_truth_space_from_scored", _spy_ts)
        mp.setattr(splink_training, "evaluate_thresholds_from_labels", _spy_ev)

        assert rt_thr._evaluate_retrain_recs(prior_lnk, prior_lnk, "lbl_oof", 2, 2)
        assert rt_thr._evaluate_retrain_recs(prior_lnk, prior_lnk, "lbl_oof", 6, 2)
        assert rt_thr._evaluate_retrain_recs(prior_lnk, prior_lnk, "lbl_oof", 1, 2)
        assert rt_thr._evaluate_retrain_recs(prior_lnk, prior_lnk, "lbl_oof", 2, 1)
        assert rt_thr._evaluate_retrain_recs(prior_lnk, None, "lbl_oof", 6, 2)
        assert [c["n_folds"] for c in oof_calls] == [2, 5]
        assert all(c["match_weight_round_to_nearest"] == pytest.approx(0.1) for c in ts_calls)
        assert len(eval_calls) == 3
        assert all(c["match_weight_round_to_nearest"] == pytest.approx(0.1) for c in eval_calls)


def test_retrain_oof_end_to_end_prior_linker_and_tf_materialization(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_retrain_round_job oof_prior_linker creation and TF materialization."""
    import fused_engine.splink_layer.em as em_mod
    import fused_engine.training.retrain_thresholds as rt_thr

    con = t_store.get_duckdb_connection()
    comp_fn, s_oof = _seed_oof_retrain_fixture(con)
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "oof"}],
            "link_mode": "dedupe_only",
            "comparisons": [comp_fn, _exact("sn")],
            "blocking": ['l."fn" = r."fn"', 'l."sn" = r."sn"'],
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v_oof_base", kind="em", applied=True, threshold_weight=0.5, settings_json=s_oof),
                LabelSet(id="ls_oof_e2e", name="OOFE2E", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                _lbl("loof1", "ls_oof_e2e", "1", "2", 1.0, "oof"),
                _lbl("loof2", "ls_oof_e2e", "3", "4", 1.0, "oof"),
                _lbl("loof3", "ls_oof_e2e", "1", "9", 0.0, "oof"),
                _lbl("loof4", "ls_oof_e2e", "3", "10", 0.0, "oof"),
            ]
        )
        s.commit()

    oof_calls: list[dict[str, Any]] = []
    tf_mat_calls: list[dict[str, Any]] = []
    orig_oof = em_mod.build_oof_scored_labels_table
    orig_mat = tr_mod.materialize_tf_tables

    def _spy_oof(*a: Any, **kw: Any) -> Any:
        oof_calls.append(dict(kw))
        return orig_oof(*a, **kw)

    def _spy_mat(*a: Any, **kw: Any) -> Any:
        tf_mat_calls.append({"cache_dir": kw.get("cache_dir"), "force": kw.get("force")})
        return orig_mat(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(tr_mod, "materialize_tf_tables", _spy_mat)
        mp.setattr(rt_thr, "build_oof_scored_labels_table", _spy_oof)
        _run_job(t_store, "j_oof_e2e", "retrain_round", {"label_set_id": "ls_oof_e2e"}, tr_mod.run_retrain_round_job)

    assert len(oof_calls) == 1
    assert oof_calls[0]["n_folds"] == 2
    assert any(c["cache_dir"] is not None and c["force"] is False for c in tf_mat_calls)


def test_cleanlab_filter_empty_unmatched_missing_table_and_threshold_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify filter_suspected_mislabels_in_table returns 0 on empty/unmatched tables, skips missing tables, and thresholds at 0.5."""
    import fused_engine.training.cleanlab_filter as cl_mod

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE lbl_empty (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, clerical_match_score DOUBLE);"
        )
        assert cl_mod.filter_suspected_mislabels_in_table(con, "lbl_empty", {}, {}, {}, tmp_path) == 0

        con.execute(
            "CREATE TABLE src_alpha (rec_id VARCHAR, fn VARCHAR); "
            "INSERT INTO src_alpha VALUES ('1', 'Alice'), ('2', 'Bob'), ('3', 'Cara'), ('4', 'Dan'); "
            "CREATE TABLE src_beta (rec_id VARCHAR, fn VARCHAR); "
            "INSERT INTO src_beta VALUES ('1', 'Zed_Beta');"
        )
        con.execute(
            "CREATE TABLE lbl_unmatched (rec_id_l VARCHAR, source_dataset_l VARCHAR, rec_id_r VARCHAR, source_dataset_r VARCHAR, clerical_match_score DOUBLE); "
            "INSERT INTO lbl_unmatched VALUES ('999', 'alpha', '998', 'alpha', 1.0);"
        )
        assert (
            cl_mod.filter_suspected_mislabels_in_table(
                con, "lbl_unmatched", {"Src_Alpha": "src_alpha"}, {"unique_id_column_name": "rec_id"}, {}, tmp_path
            )
            == 0
        )

        # Pair with missing right record is skipped without aborting subsequent valid pairs; mixed-case source alias resolves via canonical lower key.
        con.execute(
            "CREATE TABLE lbl_mix (rec_id_l VARCHAR, source_dataset_l VARCHAR, rec_id_r VARCHAR, source_dataset_r VARCHAR, clerical_match_score DOUBLE); "
            "INSERT INTO lbl_mix VALUES "
            "('1', 'alpha', '999', 'alpha', 1.0), "
            "('1', 'beta', '2', 'unknown_src', 0.5), "
            "('1', 'alpha', '3', 'alpha', 0.49), "
            "('2', 'alpha', '4', 'alpha', 1.0), "
            "('3', 'alpha', '4', 'alpha', 0.0);"
        )
        captured: dict[str, Any] = {}

        def _fake_score(
            _con: Any, _s: Any, _td: Any, pairs: list[tuple[dict[str, Any], dict[str, Any]]], **_kw: Any
        ) -> list[dict[str, Any]]:
            captured["pairs"] = pairs
            return [{"gamma_fn": True}, {"gamma_fn": float("nan")}, {"gamma_fn": None}, {"gamma_fn": 2.5}]

        def _fake_detect(
            features: list[tuple[float, ...]], labels: list[int], *, seed: int = 0
        ) -> tuple[list[bool], list[int]]:
            captured["features"] = features
            captured["labels"] = labels
            captured["seed"] = seed
            return [True, False, True, True], [1]

        monkeypatch.setattr(cl_mod, "score_pairs_wide", _fake_score)
        monkeypatch.setattr(cl_mod, "detect_noisy_labels_confident_learning", _fake_detect)
        excluded = cl_mod.filter_suspected_mislabels_in_table(
            con,
            "lbl_mix",
            {"Src_Alpha": "src_alpha", "Src_Beta": "src_beta"},
            {"unique_id_column_name": "rec_id"},
            {},
            tmp_path,
        )
        assert excluded == 1
        assert captured["seed"] == 42
        assert captured["labels"] == [0, 1, 1, 0]
        assert captured["features"] == [(0.0,), (0.0,), (0.0,), (2.5,)]
        # Verify canonical source lookup picked src_beta ('Zed_Beta') for ('1', 'beta') rather than by_uid ('Alice'),
        # while 'unknown_src' fell back to by_uid ('Bob').
        beta_pair = [p for p in captured["pairs"] if p[0]["fn"] == "Zed_Beta"]
        assert len(beta_pair) == 1
        assert beta_pair[0][1]["fn"] == "Bob"
    finally:
        con.close()


def test_cleanlab_filter_uid_column_fallbacks_and_default_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _fetch_records_map falls back cleanly from preferred uid -> unique_id -> cols[0]."""
    import fused_engine.training.cleanlab_filter as cl_mod

    con = duckdb.connect(":memory:")
    try:
        # Table 1 has (tag, unique_id) with empty settings -> must resolve unique_id, not cols[0].
        con.execute(
            "CREATE TABLE t_uid (tag VARCHAR, unique_id VARCHAR); INSERT INTO t_uid VALUES ('x', 'u1'), ('y', 'u2');"
        )
        # Table 2 has (first_pk, name) with no unique_id -> must resolve cols[0] ('first_pk'), not cols[1].
        con.execute(
            "CREATE TABLE t_first (first_pk VARCHAR, name VARCHAR); INSERT INTO t_first VALUES ('p1', 'n1'), ('p2', 'n2');"
        )
        con.execute(
            "CREATE TABLE lbl_fb (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, clerical_match_score DOUBLE); "
            "INSERT INTO lbl_fb VALUES ('u1', 's1', 'u2', 's1', 1.0), ('p1', 's2', 'p2', 's2', 0.0);"
        )
        seen_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

        def _fake_score(
            _con: Any, _s: Any, _td: Any, pairs: list[tuple[dict[str, Any], dict[str, Any]]], **_kw: Any
        ) -> list[dict[str, Any]]:
            seen_pairs.extend(pairs)
            return [{"match_weight": 3.0}, {"match_weight": -2.0}]

        monkeypatch.setattr(cl_mod, "score_pairs_wide", _fake_score)
        monkeypatch.setattr(cl_mod, "detect_noisy_labels_confident_learning", lambda _f, _l, **_kw: ([True, True], []))
        assert (
            cl_mod.filter_suspected_mislabels_in_table(
                con, "lbl_fb", {"s1": "t_uid", "s2": "t_first"}, {}, {}, tmp_path
            )
            == 0
        )
        assert len(seen_pairs) == 2
        assert {p[0].get("unique_id") or p[0].get("first_pk") for p in seen_pairs} == {"u1", "p1"}
    finally:
        con.close()


def test_label_tokens_parsing_and_quarantine_mutant_kills(tmp_path: Path) -> None:
    """Kill surviving mutants in label_tokens.py and holdout_benchmark.py seen_pairs/quarantine helpers."""
    from fused_engine.storage.models import ReviewRound

    # parse_review_pair_token: 3-part ::: rejection, case-preserving _split_side_token, longest-source sort, colon loop
    assert tr_mod.parse_review_pair_token("a:::b:::c") is None
    assert tr_mod.parse_review_pair_token("Alpha:1:::Beta:2", known_sources=["alpha", "beta"]) == (
        "Alpha",
        "1",
        "Beta",
        "2",
    )
    assert tr_mod.parse_review_pair_token("s:long:1:s:2", known_sources=["s", "s:long"]) == ("s:long", "1", "s", "2")
    assert tr_mod.parse_review_pair_token("srca::srcb:12:srcb:34", known_sources=["srca", "srcb"]) == (
        "srca",
        ":srcb:12",
        "srcb",
        "34",
    )
    assert tr_mod.parse_review_pair_token("s1:a:x:x:u2", known_sources=["s1", "x"]) == ("s1", "a", "x", "x:u2")
    assert tr_mod.parse_review_pair_token("s1::srcb:srcb:u2", known_sources=["s1", "srcb"]) == (
        "s1",
        ":srcb",
        "srcb",
        "u2",
    )

    with ProjectStore(tmp_path / "lt_mut") as st:
        st.initialize_layout("LTMut")
        st.write_config({"sources": [{"name": "alpha"}, {"name": "beta"}], "link_mode": "link_and_dedupe"})
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(version="v1", kind="em", applied=True, settings_json={"comparisons": []}),
                    LabelSet(id="ls_ho", name="HO", kind="holdout"),
                    LabelSet(id="ls_hu", name="HU", kind="human"),
                ]
            )
            s.flush()
            s.add_all(
                [
                    ReviewRound(
                        id="rr_ho",
                        label_set_id="ls_ho",
                        model_in_version="v1",
                        status="completed",
                        record_ids_json=["beta:urn:1:::beta:urn:2"],
                    ),
                    Label(
                        id="l_ho_empty_src",
                        label_set_id="ls_ho",
                        uid_l="alpha:urn:10",
                        src_l="",
                        uid_r="gamma:urn:20",
                        src_r="",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="holdout",
                    ),
                    Label(
                        id="l_hu_leak",
                        label_set_id="ls_hu",
                        uid_l="BETA:urn:1",
                        src_l="default",
                        uid_r="".join(["def", "ault"]) + ":urn:2",
                        src_r="beta",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_hu_keep",
                        label_set_id="ls_hu",
                        uid_l="90",
                        src_l="zzz",
                        uid_r="91",
                        src_r="",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_hu_case",
                        label_set_id="ls_hu",
                        uid_l="SRC_Alpha:92",
                        src_l="default",
                        uid_r="93",
                        src_r="Beta",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                ]
            )
            s.commit()

        with st.get_sqlite_session() as s:
            kept = tr_mod._query_retrain_label_rows(s, "ls_hu")
            assert {(r["unique_id_l"], r["unique_id_r"], r["queue_source"]) for r in kept} == {
                ("93", "SRC_Alpha:92", "al"),
                ("91", "90", "al"),
            }

        seen = tr_mod._collect_non_holdout_seen_pairs(st, "".join(["def", "ault"]))
        assert ("zzz", "90", "default", "91") in seen
        assert ("default", "SRC_Alpha:92", "Beta", "93") in seen
        assert ("Beta", "93", "Beta", "93") not in seen
        seen_mmm = tr_mod._collect_non_holdout_seen_pairs(st, "mmm")
        assert ("zzz", "90", "default", "91") in seen_mmm
        assert ("mmm", "90", "mmm", "91") not in seen_mmm
        assert ("alpha", "92", "Beta", "93") in seen_mmm


def test_label_tokens_and_quarantine_set_union_mutant_kills(tmp_path: Path) -> None:
    """Kill remaining surviving mutants in label_tokens.py."""
    import fused_engine.training.label_tokens as lt_mod

    assert lt_mod.parse_review_pair_token("x:x:1:x:2") == ("x", "x:1", "x", "2")
    assert lt_mod.parse_review_pair_token("u1:::") is None
    assert lt_mod._strip_quarantine_side("zeta", "alpha:123", known_sources=["zeta"]) == ("zeta", "alpha:123")
    assert lt_mod._strip_quarantine_side("zeta", "zeta:123") == ("zeta", "123")
    assert lt_mod._strip_quarantine_side("alpha", "beta:123", known_sources=["beta"]) == ("alpha", "beta:123")
    assert lt_mod._strip_quarantine_side("zeta", "beta:123", known_sources=["beta"]) == ("zeta", "beta:123")
    assert lt_mod._strip_quarantine_side("DEFAULT".lower(), "people:123", known_sources=["People"]) == ("people", "123")

    with ProjectStore(tmp_path / "lt_empty_meta") as st_em:
        st_em.initialize_layout("LTEmptyMeta")
        with st_em.get_sqlite_session() as s:
            s.execute(text("DELETE FROM meta WHERE id = 1"))
            s.commit()
            assert lt_mod._session_cfg_sources(s) == {"default"}
            s.add_all(
                [
                    ModelVersion(version="v1", kind="em", applied=True, settings_json={"comparisons": []}),
                    LabelSet(id="ls_ho", name="HO", kind="holdout"),
                    LabelSet(id="ls_hu", name="HU", kind="human"),
                ]
            )
            s.flush()
            s.add(
                ReviewRound(
                    id="rr_ho_p",
                    label_set_id="ls_ho",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["people:1:people:2"],
                )
            )
            s.add_all(
                [
                    Label(
                        id="l_ho_ab",
                        label_set_id="ls_ho",
                        uid_l="1",
                        src_l="alpha",
                        uid_r="2",
                        src_r="beta",
                        clerical_match_score=1.0,
                        reviewer="qa",
                        queue_source="holdout",
                    ),
                    Label(
                        id="l_ho_gg",
                        label_set_id="ls_ho",
                        uid_l="3",
                        src_l="gamma",
                        uid_r="4",
                        src_r="gamma",
                        clerical_match_score=1.0,
                        reviewer="qa",
                        queue_source="holdout",
                    ),
                    Label(
                        id="l_hu_ab",
                        label_set_id="ls_hu",
                        uid_l="alpha:1",
                        src_l="default",
                        uid_r="beta:2",
                        src_r="default",
                        clerical_match_score=1.0,
                        reviewer="qa",
                        queue_source="al",
                    ),
                    Label(
                        id="l_hu_keep",
                        label_set_id="ls_hu",
                        uid_l="9",
                        src_l="alpha",
                        uid_r="10",
                        src_r="beta",
                        clerical_match_score=0.0,
                        reviewer="qa",
                        queue_source="al",
                    ),
                ]
            )
            s.commit()
            q_cand, _ = lt_mod._collect_holdout_quarantine_pairs(
                s, [{"source_dataset_l": "people", "source_dataset_r": "people"}], set()
            )
            assert ("people", "1", "people", "2") in q_cand
            q_cfg, _ = lt_mod._collect_holdout_quarantine_pairs(s, [], {"people"})
            assert ("people", "1", "people", "2") in q_cfg
            rows_no_cfg = lt_mod._query_retrain_label_rows(s, "ls_hu")
            assert len(rows_no_cfg) == 1
            assert rows_no_cfg[0]["queue_source"] == "al"

    with ProjectStore(tmp_path / "lt_with_meta") as st_wm:
        st_wm.initialize_layout("LTWithMeta")
        st_wm.write_config({"sources": [{"name": "alpha"}, {"name": "beta"}]})
        with st_wm.get_sqlite_session() as s:
            s.add_all([LabelSet(id="ls_ho", name="HO", kind="holdout"), LabelSet(id="ls_hu", name="HU", kind="human")])
            s.flush()
            s.add_all(
                [
                    Label(
                        id="l_ho_ab",
                        label_set_id="ls_ho",
                        uid_l="1",
                        src_l="alpha",
                        uid_r="2",
                        src_r="beta",
                        clerical_match_score=1.0,
                        reviewer="qa",
                        queue_source="holdout",
                    ),
                    Label(
                        id="l_hu_ab",
                        label_set_id="ls_hu",
                        uid_l="alpha:1",
                        src_l="default",
                        uid_r="beta:2",
                        src_r="default",
                        clerical_match_score=1.0,
                        reviewer="qa",
                        queue_source="al",
                    ),
                    Label(
                        id="l_hu_ok",
                        label_set_id="ls_hu",
                        uid_l="5",
                        src_l="alpha",
                        uid_r="6",
                        src_r="beta",
                        clerical_match_score=0.0,
                        reviewer="qa",
                        queue_source="al",
                    ),
                ]
            )
            s.commit()
            rows_wm = lt_mod._query_retrain_label_rows(s, "ls_hu")
            assert [(r["unique_id_l"], r["unique_id_r"]) for r in rows_wm] == [("5", "6")]


def test_label_prep_and_cleanlab_filter_mutant_kills(t_store: ProjectStore) -> None:
    """Kill surviving mutants in label_prep.py and cleanlab_filter.py."""
    import fused_engine.training.cleanlab_filter as cf_mod
    import fused_engine.training.label_prep as lp_mod

    s_map, _ = lp_mod._populate_label_source_maps({"A": "tbl_a"}, {"sources": [{"name": "a", "alias": "alpha_al"}]})
    assert s_map["alpha_al"] == "A"
    assert lp_mod._is_unsure_score(-2.0) is False
    deduped = lp_mod._dedup_canonical_label_rows(
        [
            {
                "unique_id_l": "1",
                "source_dataset_l": "s",
                "unique_id_r": "2",
                "source_dataset_r": "s",
                "clerical_match_score": -1.0,
                "_prio": 0,
            },
            {
                "unique_id_l": "1",
                "source_dataset_l": "s",
                "unique_id_r": "2",
                "source_dataset_r": "s",
                "clerical_match_score": 1.0,
                "_prio": -1,
            },
        ],
        lambda u, s: (str(u), str(s)),
    )
    assert len(deduped) == 1

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE raw_lp (id INT, custom_id VARCHAR, fn VARCHAR); INSERT INTO raw_lp VALUES (1, 'x:1', 'Ada')"
    )
    con.execute("CREATE TABLE al_lp (\"RecId\" VARCHAR, fn VARCHAR); INSERT INTO al_lp VALUES ('a:1', 'Ada')")
    _, c_al = lp_mod._probe_source_uid_meta(con, "s", "raw_lp", "recid", set(), {}, {"s": "al_lp"}, ["a:1"])
    assert c_al == {"a:1"}
    _, c_cust = lp_mod._probe_source_uid_meta(con, "s", "raw_lp", "custom_id", {"other_id"}, {}, None, ["x:1"])
    assert c_cust == {"x:1"}

    con.execute("CREATE TABLE t_int (rec_id INT, fn VARCHAR); INSERT INTO t_int VALUES (1, 'Ada'), (2, 'Ada')")
    lbl_col = lp_mod._register_labels_table(
        con,
        {"ok": "t_int", "bad": "missing_lp"},
        {"unique_id_column_name": "rec_id"},
        None,
        "ls_lp_mix",
        pylist=[
            {
                "unique_id_l": "ok:a:b",
                "source_dataset_l": "ok",
                "unique_id_r": "2",
                "source_dataset_r": "ok",
                "clerical_match_score": 1.0,
            }
        ],
    )
    assert con.execute(f'SELECT rec_id_l, rec_id_r FROM "{lbl_col}"').fetchall() == [("2", "a:b")]
    lbl_empty = lp_mod._register_labels_table(con, {}, {}, None, "ls_lp_empty", [])
    assert con.execute(f'SELECT COUNT(*) FROM "{lbl_empty}"').fetchone() == (0,)

    con.execute(
        "CREATE TABLE cf_lbls (custom_id_l VARCHAR, unique_id_l VARCHAR, custom_id_r VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, clerical_match_score DOUBLE); "
        "CREATE TABLE cf_src (fn VARCHAR, custom_id INT)"
    )
    assert cf_mod._uid_col_from_labels(con, "cf_lbls", {"unique_id_column_name": "custom_id"})[0] == "custom_id_l"
    assert cf_mod._lookup_record({("people", "1"): {"id": 1}}, {}, "People", "1") == {"id": 1}
    cf_rows = (
        [(i, 100 + i, "cf_src", "cf_src", 1.0 if i < 6 else 0.0) for i in range(6)]
        + [(6, 106, "cf_src", "cf_src", 0.0)]
        + [(10 + i, 200 + i, "cf_src", "cf_src", 0.0) for i in range(6)]
    )
    con.executemany(
        "INSERT INTO cf_src VALUES (?, ?)",
        [(f"N{i}", i) for i in range(7)]
        + [(f"N{i}", 100 + i) for i in range(6)]
        + [("N6", 106)]
        + [(f"X{i}", 10 + i) for i in range(6)]
        + [(f"Y{i}", 200 + i) for i in range(6)],
    )
    con.executemany(
        "INSERT INTO cf_lbls (custom_id_l, unique_id_l, custom_id_r, unique_id_r, source_dataset_l, source_dataset_r, clerical_match_score) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(str(a), str(a), str(b), str(b), sl, sr, sc) for a, b, sl, sr, sc in cf_rows],
    )
    excl = cf_mod.filter_suspected_mislabels_in_table(
        con,
        "cf_lbls",
        {"cf_src": "cf_src"},
        {"link_type": "dedupe_only", "unique_id_column_name": "custom_id", "comparisons": [_exact("fn")]},
        {"sources": [{"name": "cf_src"}]},
        t_store.temp_dir,
    )
    assert excl >= 1


def test_retrain_and_thresholds_mutant_kills(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill surviving mutants in retrain.py and retrain_thresholds.py."""
    import fused_engine.training.retrain as rt_mod
    import fused_engine.training.retrain_thresholds as rth_mod

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_rtm (unique_id INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_rtm VALUES (1,'Alice','Smith'),(2,'Alice','Smith'),(3,'Alice','Smyth'),"
        "(4,'Bob','Jones'),(5,'Bob','Brown'),(6,'Carol','White')"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "rtm"}],
            "blocking": ["l.fn = r.fn"],
            "comparisons": [_exact("fn"), _exact("sn")],
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={"link_type": "dedupe_only", "comparisons": [_exact("fn"), _exact("sn")]},
                ),
                LabelSet(id="ls_rt_g", name="Gold", kind="gold"),
                Job(id="jm", kind="train_retrain_round", status="running", params_json={}),
                Job(id="je", kind="train_retrain_round", status="running", params_json={}),
            ]
        )
        s.flush()
        s.add_all(
            [
                _lbl("lg1", "ls_rt_g", "1", "2", 1.0, "rtm"),
                _lbl("lg2", "ls_rt_g", "1", "3", 1.0, "rtm"),
                _lbl("lg3", "ls_rt_g", "2", "3", 1.0, "rtm"),
                _lbl("lg4", "ls_rt_g", "1", "4", 0.0, "rtm"),
                _lbl("lg5", "ls_rt_g", "4", "5", 0.0, "rtm"),
                _lbl("lg6", "ls_rt_g", "5", "6", 0.0, "rtm"),
            ]
        )
        s.commit()

    _, par_s, _, _ = rt_mod._load_retrain_state(t_store, "ls_rt_g")
    assert par_s is not None
    assert (
        rt_mod._is_calibrated_threshold(
            ModelVersion(version="v9", kind="em", threshold_weight=4.8, label_count=0, settings_json={})
        )
        is True
    )

    monkeypatch.setattr(
        splink_training, "evaluate_thresholds_from_labels", lambda *_a, **kw: [{"truth_threshold": 0.0, "_kw": kw}]
    )
    assert (
        rt_mod._compute_parent_baseline_f1(
            con,
            t_store,
            {"rtm": "src_rtm"},
            t_store.read_config(),
            {"rtm": "src_rtm"},
            {},
            SimpleNamespace(),
            "lbls",
            dict(par_s),
            dict(par_s),
            0.0,
        )
        == 0.0
    )

    tf_seen: list[tuple[Any, bool]] = []
    monkeypatch.setattr(
        tr_mod, "materialize_tf_tables", lambda *_a, **kw: tf_seen.append((kw.get("cache_dir"), bool(kw.get("force"))))
    )
    eval_kws: list[dict[str, Any]] = []

    def _spy_eval_thr(*_a: Any, **kw: Any) -> list[dict[str, Any]]:
        eval_kws.append(kw)
        return [{"truth_threshold": 0.0}]

    monkeypatch.setattr(splink_training, "evaluate_thresholds_from_labels", _spy_eval_thr)
    assert (
        rt_mod._compute_parent_baseline_f1(
            con,
            t_store,
            {"rtm": "src_rtm"},
            t_store.read_config(),
            {"rtm": "src_rtm"},
            {},
            SimpleNamespace(),
            "lbls",
            {"link_type": "dedupe_only", "comparisons": [_exact("fn")]},
            dict(par_s),
            0.0,
        )
        == 0.0
    )
    assert tf_seen[-1] == (t_store.cache_dir, False)
    assert eval_kws[-1]["match_weight_round_to_nearest"] == pytest.approx(0.1)

    saved_m: dict[str, Any] = {}
    rt_mod._retrain_estimate_m_stage(
        JobContext("jm", "train_retrain_round", {}, t_store, threading.Event()),
        SimpleNamespace(_settings_obj=SimpleNamespace(as_dict=lambda: {"comparisons": []})),
        "lbls",
        6,
        False,
        "v1",
        0.0,
        saved_m,
        tmp_path / "ckpt_m.json",
    )
    assert saved_m["baseline_f1"] == 0.0

    assert rth_mod._default_retrain_settings_dict(
        {"blocking": ["l.fn = r.fn"], "comparisons": [_exact("fn")]},
        {"rtm": "src_rtm"},
        {},
        "unique_id",
        {"blocking_rules_to_generate_predictions": []},
    )["blocking_rules_to_generate_predictions"]
    assert (
        rth_mod._build_retrain_settings(
            con,
            {"unique_id_column_name": "rec_id", "comparisons": [_exact("fn")]},
            {"rtm": "src_rtm"},
            {},
            {},
            active_settings=None,
        )["unique_id_column_name"]
        == "rec_id"
    )
    assert (
        rth_mod._build_retrain_settings(
            con, {}, {"rtm": "src_rtm"}, {}, {}, {"unique_id_column_name": "custom_uid", "comparisons": [_exact("fn")]}
        )["unique_id_column_name"]
        == "custom_uid"
    )
    assert rth_mod._rec_at_threshold([{"truth_threshold": -1.0, "p": 0.4, "n": 0.6}], 0.5)["accuracy"] == pytest.approx(
        0.6
    )

    recs_sel: list[dict[str, Any]] = [
        {"truth_threshold": None, "precision": 1.0, "recall": 1.0},
        {"truth_threshold": 0.0, "f1": 0.5, "accuracy": -0.5, "tn": 1.0, "tp": 1.0, "precision": 0.5, "recall": 1.0},
        {"truth_threshold": 0.2, "f1": 0.5, "tn": 1.0, "tp": 1.0, "precision": 0.6, "recall": 0.8},
        {"truth_threshold": 1.1, "f1": 0.9, "tp": 1.0, "tn": 1.0, "precision": 0.9, "recall": 0.9},
    ]
    sel_m, sel_thr = rth_mod._select_retrain_threshold_metrics(recs_sel, 12, 12, 0.0, 0.0, {}, anchor_thr=0.0)
    assert sel_thr == pytest.approx(0.5)
    assert sel_m["mcc"] == 0.0
    assert sel_m["f0_5"] == 0.0
    assert sel_m["pr_auc"] > 0.0
    rth_mod._retrain_evaluate_thresholds_stage(
        JobContext("je", "train_retrain_round", {}, t_store, threading.Event()),
        SimpleNamespace(),
        "lbls",
        6,
        3,
        3,
        0.0,
        {"thresholds_evaluated": True},
        ckpt_file=tmp_path / "ckpt_e.json",
    )


def test_retrain_job_oof_gate_and_backup_mutant_kills(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill line 424 OOF gate, backup, validate_settings, and clamp mutants in retrain.py."""
    import fused_engine.training.retrain as rt_mod
    from fused_engine.splink_layer.em import build_oof_scored_labels_table as orig_oof
    from fused_engine.splink_layer.predict import create_splink_linker

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_rp (unique_id INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_rp VALUES (1,'Alice','Smith'),(2,'Alice','Smith'),(3,'Alice','Smyth'),"
        "(4,'Bob','Jones'),(5,'Bob','Brown'),(6,'Carol','White')"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "rp"}],
            "blocking": ["l.fn = r.fn"],
            "comparisons": [_exact("fn"), _exact("sn")],
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={"link_type": "dedupe_only", "comparisons": [_exact("fn"), _exact("sn")]},
                ),
                LabelSet(id="ls_33", name="3x3", kind="human"),
                LabelSet(id="ls_12", name="1x2", kind="human"),
                LabelSet(id="ls_21", name="2x1", kind="human"),
                LabelSet(id="ls_eq", name="Eq", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                _lbl("a1", "ls_33", "1", "2", 1.0),
                _lbl("a2", "ls_33", "1", "3", 1.0),
                _lbl("a3", "ls_33", "2", "3", 1.0),
                _lbl("a4", "ls_33", "1", "4", 0.0),
                _lbl("a5", "ls_33", "4", "5", 0.0),
                _lbl("a6", "ls_33", "5", "6", 0.0),
                _lbl("b1", "ls_12", "1", "2", 1.0),
                _lbl("b2", "ls_12", "1", "4", 0.0),
                _lbl("b3", "ls_12", "4", "5", 0.0),
                _lbl("c1", "ls_21", "1", "2", 1.0),
                _lbl("c2", "ls_21", "1", "3", 1.0),
                _lbl("c3", "ls_21", "1", "4", 0.0),
                _lbl("d1", "ls_eq", "1", "2", 1.0),
                _lbl("d2", "ls_eq", "1", "3", 1.0),
                _lbl("d3", "ls_eq", "1", "4", 0.0),
                _lbl("d4", "ls_eq", "4", "5", 0.0),
            ]
        )
        s.commit()

    seen_priors: list[bool] = []
    seen_val: list[bool] = []
    orig_eval = rt_mod._retrain_evaluate_thresholds_stage

    def _spy_create(*a: Any, **kw: Any) -> Any:
        seen_val.append(bool(kw.get("validate_settings")))
        return create_splink_linker(*a, **kw)

    def _spy_eval(*a: Any, **kw: Any) -> tuple[dict[str, float], float]:
        seen_priors.append(kw.get("prior_linker") is not None)
        return orig_eval(*a, **kw)

    oof_calls = {"n": 0}

    def _spy_oof(*a: Any, **kw: Any) -> Any:
        oof_calls["n"] += 1
        return orig_oof(*a, **kw)

    monkeypatch.setattr("fused_engine.training.retrain.create_splink_linker", _spy_create)
    monkeypatch.setattr(tr_mod, "_retrain_evaluate_thresholds_stage", _spy_eval)
    monkeypatch.setattr("fused_engine.training.retrain_thresholds.build_oof_scored_labels_table", _spy_oof)
    _run_job(
        t_store,
        "j_33",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_33"},
        rt_mod.run_retrain_round_job,
    )
    _run_job(
        t_store,
        "j_12",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_12"},
        rt_mod.run_retrain_round_job,
    )
    _run_job(
        t_store,
        "j_21",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_21"},
        rt_mod.run_retrain_round_job,
    )
    monkeypatch.setattr(tr_mod, "estimate_m_from_pairwise_labels", lambda lnk, **_kw: lnk)
    monkeypatch.setattr(splink_training, "clamp_linker_probabilities", lambda _lnk: None)
    _run_job(
        t_store,
        "j_eq",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_eq"},
        rt_mod.run_retrain_round_job,
    )
    assert seen_priors == [True, False, False, False]
    assert oof_calls["n"] >= 1
    assert seen_val
    assert all(v is False for v in seen_val)
    assert (t_store.project_dir / "project.sqlite.bak").is_file()


def test_retrain_pool_and_clamp_none_mutant_kills(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill surviving mutants in retrain_pool.py and clamp-None fallback in retrain.py."""
    import fused_engine.training.retrain as rt_mod
    import fused_engine.training.retrain_pool as rp_mod

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_rp2 (unique_id INT, fn VARCHAR); INSERT INTO src_rp2 VALUES (1, 'Ada'), (2, 'Ada')")
    monkeypatch.setattr(splink_training, "clamp_linker_probabilities", lambda _lnk: None)
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_rc", name="RC", kind="human"),
                Job(id="j_rc", kind="train_retrain_round", status="running", params_json={}),
            ]
        )
        s.commit()
    lnk_fake = SimpleNamespace(
        _settings_obj=SimpleNamespace(
            as_dict=lambda: {"link_type": "dedupe_only", "comparisons": [_exact("fn")]}, _link_type="dedupe_only"
        )
    )
    rt_mod._retrain_save_model_stage(
        JobContext("j_rc", "train_retrain_round", {}, t_store, threading.Event()),
        con,
        t_store,
        lnk_fake,
        {"rp2": "src_rp2"},
        {"rp2": "src_rp2"},
        {"sources": [{"name": "rp2"}], "blocking": ["l.fn = r.fn"]},
        {"link_type": "dedupe_only", "comparisons": [_exact("fn")]},
        "ls_rc",
        2,
        42,
        None,
        0.0,
        {},
        {},
        tmp_path / "ckpt_rc.json",
        cleanlab_exclusion_enabled=False,
        cleanlab_excluded_count=0,
    )

    assert rp_mod._prev_pool_link_type(tmp_path / "missing.parquet", "link_only") == ("link_only", False)
    pool_dir = tmp_path / "rp_dir"
    pool_dir.mkdir(parents=True, exist_ok=True)
    prev_p = pool_dir / "review_pool_v1.parquet"
    nxt_p = pool_dir / "review_pool_v2.parquet"
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}), prev_p)
    ow_flags: list[bool] = []

    def _spy_score_noop(_l: Any, _p: Any, _n: Path, **kw: Any) -> None:
        ow_flags.append(bool(kw.get("overwrite")))

    monkeypatch.setattr(tr_mod, "score_pool_pairs", _spy_score_noop)
    assert rp_mod._write_rescored_pool(con, SimpleNamespace(), prev_p, nxt_p, "r1", "dedupe_only", True, 42) is False
    assert ow_flags == [True]
    assert not nxt_p.with_suffix(".link_type").exists()

    monkeypatch.setattr(
        tr_mod,
        "score_pool_pairs",
        lambda _l, _p, n, **_kw: pq.write_table(pa.table({"unique_id_l": pa.array([], type=pa.string())}), n),
    )
    assert rp_mod._write_rescored_pool(con, SimpleNamespace(), prev_p, nxt_p, "r1", "dedupe_only", False, 42) is True
    assert not nxt_p.with_suffix(".link_type").exists()
    assert rp_mod._rescore_round_pool(con, SimpleNamespace(), prev_p, nxt_p, "r1", "dedupe_only", False, thr_w=0.0) == (
        None,
        None,
    )

    corrupt_v1 = pool_dir / "review_pool_v1.parquet"
    corrupt_v1.unlink()
    corrupt_v1.mkdir(parents=True, exist_ok=True)
    valid_v0001 = pool_dir / "review_pool_v0001.parquet"
    pq.write_table(pa.table({"unique_id_l": ["1"]}), valid_v0001)
    assert rp_mod._find_round_prev_pool(pool_dir, "v1") == valid_v0001

    im_store: Any = SimpleNamespace(in_memory=True, pairs_dir=t_store.pairs_dir, read_config=dict)
    assert rp_mod._rescore_round_if_eligible(
        con, im_store, SimpleNamespace(), "r1", ("v1", "bh", "dedupe_only", 0.0), "v2", 0.0, None, 42
    ) == (None, None)
    assert rp_mod._rescore_round_if_eligible(
        con, t_store, None, "r1", ("v1", "bh", "dedupe_only", 0.0), "v2", 0.0, None, 42
    ) == (None, None)

    bh_rp = "bh_rp_m"
    rp_pdir = t_store.pairs_dir / bh_rp / "pool"
    rp_pdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}),
        rp_pdir / "review_pool_v1.parquet",
    )
    t_store.write_config({**t_store.read_config(), "active_blocking_hash": bh_rp})
    assert rp_mod._rescore_round_if_eligible(
        con,
        t_store,
        SimpleNamespace(_settings_obj=SimpleNamespace(_link_type="link_only")),
        "r1",
        ("v1", "", "dedupe_only", 0.0),
        "v2",
        0.0,
        None,
        42,
    ) == (None, None)
    rp_mod._update_round_on_retrain(con, t_store, None, "nonexistent_r", version="v2", thr_w=0.0)
    rp_mod._persist_completed_round(t_store, "nonexistent_r", version="v2", flips=0, flip_rate=0.0)
