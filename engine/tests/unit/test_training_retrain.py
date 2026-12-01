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


def _run_job(st: ProjectStore, jid: str, kind: str, p: dict[str, Any], fn: Callable[[JobContext], None] = tr_mod.run_training_job) -> JobContext:
    with st.get_sqlite_session() as s:
        s.add(Job(id=jid, kind=kind, status="running", params_json=p))
        s.commit()
    ctx = JobContext(job_id=jid, kind=kind, params=p, store=st, cancel_flag=threading.Event())
    fn(ctx)
    return ctx


def _lbl(lid: str, ls: str, ul: str, ur: str, sc: float, src: str = "rp") -> Label:
    return Label(id=lid, label_set_id=ls, uid_l=ul, uid_r=ur, clerical_match_score=sc, src_l=src, src_r=src, reviewer="e", queue_source="al")


def _raiser(exc: BaseException) -> Callable[..., Any]:
    def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise exc

    return _raise


def _assert_levels_clamped(levels: list[dict[str, Any]]) -> None:
    for lv in levels:
        if not lv.get("is_null_level"):
            assert 1e-6 <= lv["m_probability"] <= 1.0 - 1e-6
            assert 1e-6 <= lv["u_probability"] <= 1.0 - 1e-6


def test_retrain_uid_cast_pool_flips_snapshot_race_clamp_and_seed(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact active UID type check, scoped pool flips outside SQLite tx, always-clamping, and seed persistence."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE rp_str (unique_id VARCHAR, id INTEGER, fn VARCHAR, sn VARCHAR); INSERT INTO rp_str VALUES ('rec_1', 1, 'Alice', 'Smith'), ('rec_2', 2, 'Alice', 'Smith'), ('rec_3', 3, 'Bob', 'Jones');")
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "rp_str"}], "blocking": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")], "seed": 777})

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
        mv1 = tr_mod.save_model_version(s, t_store, unclamped, {"kind": "em", "seed": 777, "blocking_hash": "hash_active", "applied": True})
        assert mv1.seed == 777
        s.add_all([LabelSet(id="ls_neg", name="NegOnly", kind="human"), ReviewRound(id="rnd_race", label_set_id="ls_neg", model_in_version="v1", status="in_progress", record_ids_json=["rec_1:rec_2"])])
        s.flush()
        s.add(_lbl("ln1", "ls_neg", "rec_1", "rec_2", 0.0, "rp_str"))
        s.commit()
    t_store.write_config({**t_store.read_config(), "active_blocking_hash": "hash_active"})

    stale_dir = t_store.pairs_dir / "hash_stale" / "pool"
    active_dir = t_store.pairs_dir / "hash_active" / "pool"
    stale_dir.mkdir(parents=True, exist_ok=True)
    active_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"pair_id": pa.array([1], type=pa.uint64()), "match_weight": [1.0]}), stale_dir / "review_pool_v1.parquet")
    pq.write_table(pa.table({"pair_id": pa.array([1], type=pa.uint64()), "match_weight": [-1.0]}), stale_dir / "review_pool_v2.parquet")
    pq.write_table(pa.table({"unique_id_l": ["rec_1"], "unique_id_r": ["rec_2"], "match_weight": [1.0], "pair_id": pa.array([1], type=pa.uint64())}), active_dir / "review_pool_v1.parquet")

    def _fail_pool(*_a: Any, **_kw: Any) -> Any:
        with t_store.get_sqlite_session() as cs:
            cs.add(LabelSet(id="ls_concurrent", name="Concurrent", kind="human"))
            cs.commit()
        raise RuntimeError("boom")

    monkeypatch.setattr(tr_mod, "score_pool_pairs", _fail_pool)
    _run_job(t_store, "j_neg", "train_retrain_round", {"kind": "retrain_round", "label_set_id": "ls_neg", "round_id": "rnd_race"}, tr_mod.run_retrain_round_job)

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
        con, {"rp_str": "rp_str"}, t_store.read_config(), None, "ls_neg", [{"unique_id_l": "rec_1", "source_dataset_l": "rp_str", "unique_id_r": "rec_2", "source_dataset_r": "rp_str", "clerical_match_score": 0.0}]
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
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "left"}, {"name": "right"}], "link_mode": link_mode, "blocking": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")], "seed": 42})
    with t_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                applied=True,
                threshold_weight=0.0,
                settings_json={"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "blocking_rules_to_generate_predictions": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")]},
            )
        )
        s.add(LabelSet(id="ls_ms_lt", name="MultiSourceLinkType", kind="human"))
        s.flush()
        s.add_all(
            [
                Label(id="lms1", label_set_id="ls_ms_lt", uid_l="1", uid_r="1", src_l="left", src_r="right", clerical_match_score=1.0, reviewer="e", queue_source="al"),
                Label(id="lms2", label_set_id="ls_ms_lt", uid_l="1", uid_r="2", src_l="left", src_r="right", clerical_match_score=0.0, reviewer="e", queue_source="al"),
            ]
        )
        s.commit()

    _run_job(t_store, f"j_rt_{link_mode}", "train_retrain_round", {"kind": "retrain_round", "label_set_id": "ls_ms_lt"}, tr_mod.run_retrain_round_job)

    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        assert mv2.settings_json["link_type"] == link_mode


def test_retrain_round_link_only_parent_on_single_source_resolves_dedupe_only(t_store: ProjectStore) -> None:
    """Verify run_retrain_round_job resolves link_type='dedupe_only' when a link_only parent is retrained on 1 source."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_only (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_only VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Smith'), (3, 'Bob', 'Jones')")
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "only"}], "link_mode": "link_only", "blocking": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")], "seed": 42})
    with t_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                applied=True,
                threshold_weight=0.0,
                settings_json={"link_type": "link_only", "unique_id_column_name": "unique_id", "blocking_rules_to_generate_predictions": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")]},
            )
        )
        s.add(LabelSet(id="ls_1s_lt", name="SingleSourceLinkType", kind="human"))
        s.flush()
        s.add_all([_lbl("l1s1", "ls_1s_lt", "1", "2", 1.0, "only"), _lbl("l1s2", "ls_1s_lt", "1", "3", 0.0, "only")])
        s.commit()

    _run_job(t_store, "j_rt_1s", "train_retrain_round", {"kind": "retrain_round", "label_set_id": "ls_1s_lt"}, tr_mod.run_retrain_round_job)

    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        assert mv2.settings_json["link_type"] == "dedupe_only"


def test_update_round_on_retrain_respects_prev_pool_link_type(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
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
                ModelVersion(version="v1", kind="em", blocking_hash=bhash, applied=True, settings_json={"link_type": "link_only"}),
                ModelVersion(version="v2", parent_version="v1", kind="labels", blocking_hash=bhash, applied=False, settings_json={"link_type": "link_and_dedupe"}),
                ModelVersion(version="v3", parent_version="v1", kind="labels", blocking_hash=bhash, applied=False, settings_json={"link_type": "link_only"}),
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
    assert (pdir / "review_pool_v3.link_type").read_text(encoding="utf-8") == "link_only|777"
    assert flip_kwargs[-1]["threshold_weight"] == pytest.approx(1.5)
    assert flip_kwargs[-1]["prev_threshold_weight"] == pytest.approx(0.5)


def test_em_sessions_propagate_cancellation_and_interrupts(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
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


def test_round_retrain_propagates_cancellation_and_logs_pool_errors(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Verify _update_round_on_retrain re-raises cancellation without completing ReviewRound and logs warning on non-cancellation error."""
    bhash = "bhash_pool_cancel"
    t_store.write_config({**t_store.read_config(), "active_blocking_hash": bhash})
    pdir = t_store.pairs_dir / bhash / "pool"
    pdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [-1.0]}), pdir / "review_pool_v1.parquet")
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", blocking_hash=bhash, applied=True, settings_json={"link_type": "dedupe_only"}),
                ModelVersion(version="v2", parent_version="v1", kind="labels", blocking_hash=bhash, applied=False, settings_json={"link_type": "dedupe_only"}),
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


def test_retrain_round_cancel_during_pool_rescore_resumes_without_duplicate_model(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cancelling run_retrain_round_job during score_pool_pairs checkpoints mv.version and resumes without inserting a duplicate ModelVersion."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE rp (unique_id VARCHAR, fn VARCHAR, sn VARCHAR); INSERT INTO rp VALUES ('1','Alice','Smith'),('2','Alice','Smith'),('3','Bob','Jones'),('4','Cara','Jones');")
    bhash = "bh_resume_pool"
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "rp"}], "active_blocking_hash": bhash, "blocking": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")]})
    pdir = t_store.pairs_dir / bhash / "pool"
    pdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [-1.0]}), pdir / "review_pool_v1.parquet")

    v1_settings = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "blocking_rules_to_generate_predictions": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")]}
    params = {"kind": "retrain_round", "label_set_id": "ls_res", "round_id": "rnd_res"}
    with t_store.get_sqlite_session() as s:
        s.add_all([ModelVersion(version="v1", kind="em", blocking_hash=bhash, applied=True, threshold_weight=0.0, settings_json=v1_settings), LabelSet(id="ls_res", name="ResumeLS", kind="human")])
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
        con.execute("CREATE TABLE norm_rp (unique_id BIGINT, fn VARCHAR, sn VARCHAR); INSERT INTO norm_rp VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Smith'), (3, 'Bob', 'Jones'), (4, 'Bob', 'Brown');")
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
            assert [m.version for m in s.scalars(select(ModelVersion).order_by(ModelVersion.version)).all()] == ["v1", "v2"]
    finally:
        st.close()
        if isinstance(bd := getattr(st, "_in_memory_base_dir", None), Path) and bd.exists():
            shutil.rmtree(bd, ignore_errors=True)


def test_retrain_null_yaml_blocking_list_does_not_raise_type_error(t_store: ProjectStore) -> None:
    """Verify _retrain_blocking_rules and run_retrain_round_job fallback tolerate blocking: null in project.yaml."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE norm_rp (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_rp VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones');")
    assert tr_mod._retrain_blocking_rules(con, {"rp": "norm_rp"}, {"blocking": None}, {"blocking_rules_to_generate_predictions": ["l.surname = r.surname"]}) == ["l.surname = r.surname"]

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


def test_retrain_round_pre_cancel_and_missing_or_empty_label_set_errors(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_retrain_round_job checks cancellation before _load_retrain_state and raises 404/422 for missing/empty label sets."""
    cancel_flag = threading.Event()
    cancel_flag.set()
    monkeypatch.setattr(tr_mod, "_load_retrain_state", _raiser(AssertionError("_load_retrain_state must not run when pre-cancelled")))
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


def test_pool_flip_error_em_prop_floor_and_missing_parent_rollback(t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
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
    monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", lambda _lnk, **kw: seen_props.append(float(kw["record_sample_proportion"])))
    tr_mod._run_em_sessions(JobContext("j_floor_50", "train_em", {}, t_store, threading.Event()), SimpleNamespace(), ["l.fn = r.fn"], 1, 50, {"record_sample_proportion": 0.05})
    tr_mod._run_em_sessions(JobContext("j_floor_5", "train_em", {}, t_store, threading.Event()), SimpleNamespace(), ["l.fn = r.fn"], 1, 5, {"record_sample_proportion": 0.1})
    assert seen_props == [pytest.approx(0.2), pytest.approx(1.0)]

    with t_store.get_sqlite_session() as s:
        s.commit()
        s.execute(text("PRAGMA foreign_keys = OFF"))
        s.add(ModelVersion(version="v_orphan", parent_version="v_missing", kind="labels", applied=True, settings_json={"link_type": "dedupe_only"}))
        s.commit()
        s.execute(text("PRAGMA foreign_keys = ON"))
        with pytest.raises(tr_mod.ModelVersionNotFoundError, match="v_missing"):
            tr_mod.rollback_model_version(s, t_store, target_version=None)


def test_retrain_round_threshold_shrinkage_and_all_positive_guard(t_store: ProjectStore) -> None:
    """Verify run_retrain_round_job keeps parent_thr when neg_cnt < 2 and shrinks threshold drift on 10 labels."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE shr_src (unique_id INT, fn VARCHAR); INSERT INTO shr_src VALUES (1,'ada'),(2,'ada'),(3,'ada'),(4,'ada'),(5,'bob'),(6,'cam'),(7,'dan'),(8,'eli'),(9,'fay'),(10,'gus');")
    comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True, "label_for_charts": "Null"},
            {"sql_condition": '"fn_l" = "fn_r"', "label_for_charts": "Exact", "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    s_json = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "probability_two_random_records_match": 0.2, "comparisons": [comp], "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"']}
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "shr_src"}], "link_mode": "dedupe_only", "comparisons": [comp]})
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [ModelVersion(version="v1", kind="em", blocking_hash="h_shr", applied=True, threshold_weight=3.0, settings_json=s_json), LabelSet(id="ls_pos", name="PosOnly", kind="human"), LabelSet(id="ls_ten", name="TenLbl", kind="human")]
        )
        s.flush()
        s.add_all(
            [
                Label(label_set_id="ls_pos", uid_l="1", src_l="shr_src", uid_r="2", src_r="shr_src", clerical_match_score=1.0, reviewer="u", queue_source="human"),
                Label(label_set_id="ls_pos", uid_l="3", src_l="shr_src", uid_r="4", src_r="shr_src", clerical_match_score=1.0, reviewer="u", queue_source="human"),
            ]
        )
        ten_pairs = [(1, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0), (3, 4, 1.0), (1, 5, 0.0), (2, 6, 0.0), (3, 7, 0.0), (4, 8, 0.0), (5, 9, 0.0), (6, 10, 0.0)]
        s.add_all([Label(label_set_id="ls_ten", uid_l=str(a), src_l="shr_src", uid_r=str(b), src_r="shr_src", clerical_match_score=sc, reviewer="u", queue_source="human") for a, b, sc in ten_pairs])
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
    con.execute("CREATE TABLE mr_src (unique_id INT, fn VARCHAR); INSERT INTO mr_src VALUES (1,'ada'),(2,'ada'),(3,'bob'),(4,'cam'),(5,'dan'),(6,'dan'),(7,'eli'),(8,'fay'),(9,'gus'),(10,'hal'),(11,'ivy'),(12,'ivy');")
    st.write_config({**st.read_config(), "sources": [{"name": "mr_src"}], "link_mode": "dedupe_only", "comparisons": [comp], "blocking": ['l."fn" = r."fn"']})
    with st.get_sqlite_session() as s:
        s.add_all([ModelVersion(version="v1", kind="em", blocking_hash="h_mr", applied=True, threshold_weight=2.4, settings_json=s_json), LabelSet(id="ls_mr", name="MR", kind="human")])
        s.commit()
    return st


def test_multi_round_retrain_matches_single_batch_bayes_and_chains_parent_mv(tmp_path: Path) -> None:
    """Verify multi-round retraining anchors m and threshold shrinkage to EM root v1 while using parent_mv for lineage and baseline_f1."""
    comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.6, "u_probability": 0.1, "tf_adjustment_column": "fn", "tf_adjustment_weight": 1.0},
            {"sql_condition": "ELSE", "m_probability": 0.4, "u_probability": 0.9},
        ],
    }
    s_json = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "probability_two_random_records_match": 0.1, "comparisons": [comp], "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"']}
    r1_pairs = [("1", "2", 1.0), ("1", "3", 1.0), ("2", "4", 1.0), ("3", "4", 0.0), ("4", "5", 0.0)]
    r2_pairs = [("5", "6", 1.0), ("11", "12", 1.0), ("5", "7", 1.0), ("7", "8", 0.0), ("9", "10", 0.0)]

    st_seq = _seed_bayes_store(tmp_path / "seq", comp, s_json)
    st_one = _seed_bayes_store(tmp_path / "one", comp, s_json)
    try:
        with st_seq.get_sqlite_session() as s:
            s.add(ReviewRound(id="rr1", label_set_id="ls_mr", model_in_version="v1", status="ready_to_retrain"))
            s.add_all([_lbl(f"r1_{i}", "ls_mr", u1, u2, sc, "mr_src") for i, (u1, u2, sc) in enumerate(r1_pairs)])
            s.commit()
        _run_job(st_seq, "j_mr_1", "retrain_round", {"label_set_id": "ls_mr", "round_id": "rr1", "applied": True}, tr_mod.run_retrain_round_job)

        with st_seq.get_sqlite_session() as s:
            s.add(ReviewRound(id="rr2", label_set_id="ls_mr", model_in_version="v2", status="ready_to_retrain"))
            s.add_all([_lbl(f"r2_{i}", "ls_mr", u1, u2, sc, "mr_src") for i, (u1, u2, sc) in enumerate(r2_pairs)])
            s.commit()
        _run_job(st_seq, "j_mr_2", "retrain_round", {"label_set_id": "ls_mr", "round_id": "rr2"}, tr_mod.run_retrain_round_job)
        _run_job(st_seq, "j_mr_3", "retrain_round", {"label_set_id": "ls_mr"}, tr_mod.run_retrain_round_job)

        with st_one.get_sqlite_session() as s:
            s.add_all([_lbl(f"all_{i}", "ls_mr", u1, u2, sc, "mr_src") for i, (u1, u2, sc) in enumerate([*r1_pairs, *r2_pairs])])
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
            m_seq = [lv["m_probability"] for lv in v3.settings_json["comparisons"][0]["comparison_levels"] if not lv.get("is_null_level")]
            m_one = [lv["m_probability"] for lv in v_single.settings_json["comparisons"][0]["comparison_levels"] if not lv.get("is_null_level")]
            assert m_seq == pytest.approx(m_one, abs=1e-9)
            assert v3.threshold_weight == pytest.approx(v_single.threshold_weight, abs=0.15)
            assert v4.threshold_weight == pytest.approx(v_single.threshold_weight, abs=0.15)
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
    metrics_low, thr_low = tr_mod._select_retrain_threshold_metrics(recs, pos_cnt=1, neg_cnt=1, parent_thr=2.4, thr_w=2.4, saved={})
    assert thr_low == pytest.approx(2.4)
    assert metrics_low["f1"] == pytest.approx(0.5)
    assert {"f0_5", "f2", "mcc", "pr_auc"} <= set(metrics_low)

    metrics_hi, thr_hi = tr_mod._select_retrain_threshold_metrics(recs, pos_cnt=1, neg_cnt=0, parent_thr=5.0, thr_w=5.0, saved={})
    assert thr_hi == pytest.approx(5.0)
    assert metrics_hi["f1"] == pytest.approx(0.0)
    assert metrics_hi["accuracy"] == pytest.approx(0.5)


def test_retrain_all_unsure_and_unsure_override_raise_422_empty_label_set(t_store: ProjectStore) -> None:
    """Verify all-Unsure label sets and human Unsure overriding imported positive labels raise 422 EMPTY_LABEL_SET."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE uns_src (unique_id VARCHAR, fn VARCHAR); INSERT INTO uns_src VALUES ('1','Ada'),('2','Ada');")
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "uns_src"}], "comparisons": [_exact("fn")], "blocking": ['l."fn" = r."fn"']})
    with t_store.get_sqlite_session() as s:
        s.add_all([LabelSet(id="ls_uns", name="UnsureOnly", kind="human"), LabelSet(id="ls_imp_u", name="ImpU", kind="imported"), LabelSet(id="ls_ovr", name="OvrU", kind="human")])
        s.flush()
        s.add(Label(id="lu1", label_set_id="ls_uns", uid_l="1", src_l="uns_src", uid_r="2", src_r="uns_src", clerical_match_score=None, reviewer="u", queue_source="al"))
        s.add(Label(id="li1", label_set_id="ls_imp_u", uid_l="1", src_l="uns_src", uid_r="2", src_r="uns_src", clerical_match_score=1.0, reviewer="imp", queue_source="imported"))
        s.add(Label(id="lo1", label_set_id="ls_ovr", uid_l="1", src_l="default", uid_r="2", src_r="default", clerical_match_score=1.0, reviewer="u", queue_source="al"))
        s.commit()

    with pytest.raises(FuseProblemError) as exc_uns:
        _run_job(t_store, "j_uns_1", "retrain_round", {"label_set_id": "ls_uns"}, tr_mod.run_retrain_round_job)
    assert exc_uns.value.status_code == 422
    assert exc_uns.value.code == "EMPTY_LABEL_SET"

    with t_store.get_sqlite_session() as s:
        s.add(Label(id="lo2", label_set_id="ls_ovr", uid_l="2", src_l="default", uid_r="1", src_r="default", clerical_match_score=None, reviewer="u", queue_source="al"))
        s.commit()
    with pytest.raises(FuseProblemError) as exc_ovr:
        _run_job(t_store, "j_uns_2", "retrain_round", {"label_set_id": "ls_ovr"}, tr_mod.run_retrain_round_job)
    assert exc_ovr.value.status_code == 422
    assert exc_ovr.value.code == "EMPTY_LABEL_SET"
    assert tr_mod._resolve_retrain_prior(t_store, None) == (None, tr_mod.DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT)
    with t_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v_lbl_root", parent_version=None, kind="labels", threshold_weight=1.1, settings_json={"comparisons": [_exact("fn")]}))
        s.commit()
    assert tr_mod._resolve_retrain_prior(t_store, "v_lbl_root") == (None, tr_mod.DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT)


def test_retrain_uncalibrated_parent_anchor_empty_pool_none_and_ubigint_hugeint_pks(t_store: ProjectStore, tmp_path: Path) -> None:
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
    s_json = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "probability_two_random_records_match": 0.05, "comparisons": [comp], "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"']}
    bhash = "bh_empty_pool"
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "ub_rt"}], "link_mode": "dedupe_only", "active_blocking_hash": bhash, "comparisons": [comp], "blocking": ['l."fn" = r."fn"']})
    pdir = t_store.pairs_dir / bhash / "pool"
    pdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": pa.array([], type=pa.uint64()), "unique_id_r": pa.array([], type=pa.uint64()), "match_weight": pa.array([], type=pa.float64())}), pdir / "review_pool_v1.parquet")

    u = [f"1000000000000000000{i}" for i in range(1, 7)]
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", blocking_hash=bhash, applied=True, threshold_weight=2.4, settings_json=s_json),
                LabelSet(id="ls_ub", name="UB", kind="human"),
                ReviewRound(id="rr_ub", label_set_id="ls_ub", model_in_version="v1", status="ready_to_retrain"),
            ]
        )
        s.flush()
        s.add_all([_lbl("lub1", "ls_ub", u[0], u[1], 1.0, "ub_rt"), _lbl("lub2", "ls_ub", u[2], u[3], 1.0, "ub_rt"), _lbl("lub3", "ls_ub", u[0], u[4], 0.0, "ub_rt"), _lbl("lub4", "ls_ub", u[2], u[5], 0.0, "ub_rt")])
        s.commit()

    con.execute("CREATE TABLE hg_rt (unique_id UHUGEINT, fn VARCHAR); INSERT INTO hg_rt VALUES (20000000000000000000000000000000000001::UHUGEINT, 'ada');")

    # Act
    _run_job(t_store, "j_ub_rt", "retrain_round", {"label_set_id": "ls_ub", "round_id": "rr_ub"}, tr_mod.run_retrain_round_job)
    hg_tbl = tr_mod._register_labels_table(
        con,
        {"hg_rt": "hg_rt"},
        {"sources": [{"name": "hg_rt"}]},
        None,
        "ls_hg",
        [{"unique_id_l": "20000000000000000000000000000000000001", "source_dataset_l": "hg_rt", "unique_id_r": "20000000000000000000000000000000000001", "source_dataset_r": "hg_rt", "clerical_match_score": 1.0}],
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
