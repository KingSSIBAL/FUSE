"""Unit tests for EM/u model training, checkpoints, model activation, and training router."""

from __future__ import annotations

import contextlib
import json
import threading
from typing import TYPE_CHECKING, Any, cast

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

import fused_engine.api.routers.training as tr_router
import fused_engine.predict as pred_mod
import fused_engine.sqlutil as su
import fused_engine.training as tr_mod
from fused_engine import blocking as bc
from fused_engine.cache import cache, invalidate_cache_sync
from fused_engine.jobs.context import JobCancelledException, JobContext
from fused_engine.splink_layer import training as splink_training
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.storage.models import Job, Label, LabelSet, ModelVersion
from fused_engine.storage.store import ProjectStore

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


def _assert_comparisons_clamped(comparisons: list[dict[str, Any]]) -> None:
    for comp in comparisons:
        for lv in comp["comparison_levels"]:
            if not lv.get("is_null_level"):
                assert 1e-6 <= lv["m_probability"] <= 1.0 - 1e-6
                assert 1e-6 <= lv["u_probability"] <= 1.0 - 1e-6


def test_validate_training_params_coverage_and_cancel_guards(t_store: ProjectStore) -> None:
    """Verify validate_training_params error guards, _ensure_em_comparison_coverage, and pre-cancelled training."""
    invalid_cases: tuple[tuple[dict[str, Any], str], ...] = (
        ({"max_pairs": 0}, "max_pairs must be greater than 0"),
        ({"max_pairs": -5}, "max_pairs must be greater than 0"),
        ({"record_sample_proportion": 0.0}, "record_sample_proportion must be greater than 0"),
        ({"label_set_id": "missing_ls"}, "Label set 'missing_ls' does not exist"),
        ({"kind": "retrain_round"}, "label_set_id is required"),
    )
    for bad, pattern in invalid_cases:
        with pytest.raises(ValueError, match=pattern):
            tr_mod.validate_training_params(bad, t_store)

    r0 = ["l.surname = r.surname"]
    c2 = [{"output_column_name": "surname"}, {"output_column_name": "first_name"}]
    covered = tr_mod._ensure_em_comparison_coverage(r0, c2, [*r0, 'l."first_name" = r."first_name"'])
    assert 'l."first_name" = r."first_name"' in covered

    flag = threading.Event()
    flag.set()
    cancelled_ctx = JobContext("jc", "train_em", {"kind": "em"}, t_store, flag)
    with pytest.raises(JobCancelledException):
        tr_mod.run_training_job(cancelled_ctx)


def test_fast_em_flags_large_sampling_and_clamping(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify P-09 fast EM flags, >500k row sampling defaults, and S-18 [1e-6, 1-1e-6] probability clamping."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE sc (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO sc VALUES (1,'f','x'),(2,'f','y'),(3,'g','x')")
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "sc"}], "link_mode": "dedupe_only", "blocking": ["l.fn = r.fn"], "comparisons": [_exact("fn"), _exact("sn")]})

    calls: list[dict[str, Any]] = []

    def _mock_em(linker: Any, **kw: Any) -> None:
        calls.append(kw)
        for comp in linker._settings_obj.comparisons:
            for lvl in comp.comparison_levels:
                if not getattr(lvl, "is_null_level", False):
                    lvl._m_probability = 0.0
                    lvl._u_probability = 1.0

    monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _mock_em)
    _run_job(t_store, "j_clamp", "train_em", {"kind": "em"})
    assert len(calls) > 0
    assert all(c["fix_u_probabilities"] is True for c in calls)
    assert all(c["estimate_without_term_frequencies"] is True for c in calls)

    with t_store.get_sqlite_session() as s:
        mv = s.get(ModelVersion, "v1")
        assert mv is not None
        _assert_comparisons_clamped(mv.settings_json["comparisons"])

    calls.clear()
    lnk = create_splink_linker(con, {"sc": "sc"}, {"link_type": "dedupe_only", "comparisons": [_exact("fn")]}, t_store.temp_dir, validate_settings=False)
    ctx_big = JobContext("j_big", "train_em", {}, t_store, threading.Event())
    tr_mod._run_em_sessions(ctx_big, lnk, ["l.fn = r.fn"], 1, 1_000_000, {})
    assert calls[0]["max_pairs"] == 1_000_000
    assert calls[0]["record_sample_proportion"] == pytest.approx(0.5)


def test_training_and_retrain_cleanup_splink_tables_and_close_cursor(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_training_job and run_retrain_round_job drop Splink/label tables and close cursors on success and failure."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE sc_cln (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO sc_cln VALUES (1,'Alice','Smith'),(2,'Bob','Smith')")
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "sc_cln"}], "blocking": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")]})

    cursors: list[Any] = []
    orig_get_cursor = t_store.get_duckdb_cursor

    def _track_cursor() -> Any:
        c = orig_get_cursor()
        cursors.append(c)
        return c

    monkeypatch.setattr(t_store, "get_duckdb_cursor", _track_cursor)
    _run_job(t_store, "j_cln_tr", "train_em", {"kind": "em"})
    assert len(cursors) > 0
    for c in cursors:
        with pytest.raises(duckdb.ConnectionException):
            c.execute("SELECT 1")
    leftover = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'").fetchall()]
    assert leftover == []

    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_fail", name="Fail", kind="human"))
        s.flush()
        s.add(_lbl("lf1", "ls_fail", "1", "2", 1.0, "sc_cln"))
        s.commit()

    prev_cnt = len(cursors)
    monkeypatch.setattr(tr_mod, "estimate_m_from_pairwise_labels", _raiser(RuntimeError("m fail")))
    with pytest.raises(RuntimeError, match="m fail"):
        _run_job(t_store, "j_cln_rt_fail", "train_retrain_round", {"kind": "retrain_round", "label_set_id": "ls_fail"}, tr_mod.run_retrain_round_job)
    assert len(cursors) > prev_cnt
    for c in cursors[prev_cnt:]:
        with pytest.raises(duckdb.ConnectionException):
            c.execute("SELECT 1")
    leftover_after_fail = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_labels_%'").fetchall()]
    assert leftover_after_fail == []


@pytest.mark.asyncio
async def test_training_router_seed_canonical_lookup_and_tables_cache(client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify submit_training validates before persisting seed, _switch_model handles canonical IDs/HTTP 400, and charts+tables caches invalidate."""
    temp_project_store.write_config({**temp_project_store.read_config(), "seed": 111})
    bad_res = await client.post("/api/v1/training/run", json={"kind": "retrain_round", "label_set_id": "nonexistent_ls", "seed": 999})
    assert bad_res.status_code == 400
    assert temp_project_store.read_config()["seed"] == 111

    with temp_project_store.get_sqlite_session() as s:
        s.add_all([ModelVersion(version="v1", kind="em", applied=False), ModelVersion(version="v2", parent_version="v1", kind="labels", applied=True)])
        s.commit()

    @cache(namespace="charts")
    def _c() -> int:
        return 1

    @cache(namespace="tables")
    def _t() -> int:
        return 2

    invalidate_cache_sync()
    calls = 0

    @cache(namespace="tables")
    def _t_cnt() -> int:
        nonlocal calls
        calls += 1
        return calls

    assert _c() == 1
    assert _t() == 2
    assert _t_cnt() == 1
    assert _t_cnt() == 1

    act_res = await client.post("/api/v1/training/models/v0001/apply")
    assert act_res.status_code == 200
    assert act_res.json()["version"] == "v1"
    assert _t_cnt() == 2

    with temp_project_store.get_sqlite_session() as s:
        assert s.get(ModelVersion, "v1") is not None
    rb_err = await client.post("/api/v1/training/models/v1/rollback")
    assert rb_err.status_code == 200

    del_res = await client.delete("/api/v1/training/models/v2")
    assert del_res.status_code == 200
    assert _t_cnt() == 3

    monkeypatch.setattr(tr_router, "rollback_model_version", _raiser(tr_mod.ModelVersionRollbackError("root")))
    err_res = await client.post("/api/v1/training/models/v1/apply")
    assert err_res.status_code == 400


def test_activate_target_preserves_scored_pairs_count_after_hydrate(t_store: ProjectStore) -> None:
    """Verify _activate_target runs hydrate_views() before set_table_count('scored_pairs', ...) so fresh count survives."""
    con = t_store.get_duckdb_connection()
    bhash = "bhash_act"
    t_store.write_config({**t_store.read_config(), "active_blocking_hash": bhash})
    for ver, nrows in (("v1", 3), ("v2", 5)):
        sdir = t_store.pairs_dir / bhash / "scored" / ver
        sdir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"unique_id_l": list(range(nrows)), "unique_id_r": list(range(10, 10 + nrows)), "match_weight": [1.0] * nrows}), sdir / "scored_slice_1_part_1.parquet")

    with t_store.get_sqlite_session() as s:
        mv1 = ModelVersion(version="v1", kind="em", blocking_hash=bhash, applied=False, settings_json={"comparisons": []})
        mv2 = ModelVersion(version="v2", parent_version="v1", kind="labels", blocking_hash=bhash, applied=True, settings_json={"comparisons": []})
        s.add_all([mv1, mv2])
        s.commit()

        tr_mod._activate_target(s, t_store, mv1)
        assert t_store.get_table_count("scored_pairs") == 3
        assert t_store.get_table_counts().get("scored_pairs") == 3
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (3,)

        tr_mod._activate_target(s, t_store, mv2)
        assert t_store.get_table_count("scored_pairs") == 5
        assert t_store.get_table_counts().get("scored_pairs") == 5
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (5,)

        mv3 = ModelVersion(version="v3", parent_version="v2", kind="labels", blocking_hash=bhash, applied=False, settings_json={"comparisons": []})
        s.add(mv3)
        s.commit()
        tr_mod._activate_target(s, t_store, mv3)
        assert t_store.get_table_count("scored_pairs") is None
        assert "scored_pairs" not in t_store.get_table_counts()


@pytest.mark.parametrize(("disk_ver", "active_ver"), [("v1", "v0001"), ("v0001", "v1")])
def test_sync_activated_store_matches_padded_and_unpadded_versions(disk_ver: str, active_ver: str, tmp_path: Path) -> None:
    """Verify _sync_activated_store resolves v1 <-> v0001 padding alongside v2 on disk."""
    with ProjectStore(tmp_path / f"pad_act_{disk_ver}_{active_ver}") as st:
        st.initialize_layout("PadActivate")
        bhash = "bhash_pad_act"
        st.write_config({**st.read_config(), "active_blocking_hash": bhash})
        for ver, nrows in ((disk_ver, 3), ("v2", 5)):
            sdir = st.pairs_dir / bhash / "scored" / ver
            sdir.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"unique_id_l": list(range(nrows)), "unique_id_r": list(range(10, 10 + nrows)), "match_weight": [1.0] * nrows}), sdir / "part.parquet")

        with st.get_sqlite_session() as s:
            mv1 = ModelVersion(version=active_ver, kind="em", blocking_hash=bhash, applied=False, settings_json={"comparisons": []})
            mv2 = ModelVersion(version="v2", parent_version=active_ver, kind="labels", blocking_hash=bhash, applied=True, settings_json={"comparisons": []})
            s.add_all([mv1, mv2])
            s.commit()

            tr_mod._activate_target(s, st, mv1)
            assert st.get_table_count("scored_pairs") == 3
            assert st.get_table_counts().get("scored_pairs") == 3
            assert st.get_duckdb_connection().execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (3,)


def _train_initial_blocking_hash_with_flaky_uow(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> tuple[duckdb.DuckDBPyConnection, list[str], str, str]:
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_bh (unique_id INT, fn VARCHAR, sn VARCHAR, city VARCHAR); "
        "INSERT INTO src_bh VALUES (1, 'Alice', 'Smith', 'London'), (2, 'Alice', 'Smith', 'Bristol'), "
        "(3, 'Bob', 'Jones', 'Paris'), (4, 'Bob', 'Smyth', 'Paris'), (5, 'Cara', 'Clark', 'Paris')"
    )
    rule_a = ["l.sn = r.sn"]
    rule_b = ["l.city = r.city"]
    bhash_a = pred_mod.compute_blocking_hash(con, {"bh": "src_bh"}, rule_a)
    bhash_b = pred_mod.compute_blocking_hash(con, {"bh": "src_bh"}, rule_b)
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "bh"}], "link_mode": "dedupe_only", "blocking": rule_a, "comparisons": [_exact("sn"), _exact("fn")], "seed": 42})

    orig_uow = t_store.uow
    attempts = {"n": 0}

    @contextlib.contextmanager
    def _flaky_uow() -> Generator[Any, None, None]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise OperationalError("BEGIN IMMEDIATE", {}, Exception("database is locked"))
        with orig_uow() as s:
            yield s

    monkeypatch.setattr(t_store, "uow", _flaky_uow)
    _run_job(t_store, "j_bh_tr", "train_em", {"kind": "em"})
    monkeypatch.setattr(t_store, "uow", orig_uow)
    assert attempts["n"] >= 2

    with t_store.get_sqlite_session() as s:
        mv1 = s.get(ModelVersion, "v1")
        assert mv1 is not None
        assert mv1.blocking_hash == bhash_a
    assert json.loads((t_store.models_dir / "v1" / "manifest.json").read_text(encoding="utf-8"))["blocking_hash"] == bhash_a
    assert (t_store.models_dir / "v1" / "settings.json").is_file()
    assert not (t_store.models_dir / "v1" / "model.json").exists()
    return con, rule_b, bhash_a, bhash_b


def test_model_version_blocking_hash_sync_uow_retry_and_artifacts(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify training/retrain/predict sync blocking_hash, _activate_target hydrates target blocking_hash, save_model_version retries locks, and omits model.json."""
    con, rule_b, bhash_a, bhash_b = _train_initial_blocking_hash_with_flaky_uow(t_store, monkeypatch)

    _run_job(t_store, "j_bh_p1", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0, "score_floor": -15.0}, pred_mod.run_predict_job)
    assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (1,)

    t_store.write_config({**t_store.read_config(), "blocking": rule_b})
    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_bh", name="BH", kind="human"))
        s.flush()
        s.add_all([_lbl("lbh1", "ls_bh", "4", "3", 1.0, "bh"), _lbl("lbh2", "ls_bh", "5", "1", 0.0, "bh")])
        s.commit()
    _run_job(t_store, "j_bh_rt", "train_retrain_round", {"kind": "retrain_round", "label_set_id": "ls_bh"}, tr_mod.run_retrain_round_job)

    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        assert mv2.blocking_hash == bhash_b
        mv2.blocking_hash = "initial"
        s.commit()
    assert json.loads((t_store.models_dir / "v2" / "manifest.json").read_text(encoding="utf-8"))["blocking_hash"] == bhash_b
    assert not (t_store.models_dir / "v2" / "model.json").exists()
    assert t_store.read_config()["active_blocking_hash"] == bhash_a

    _run_job(t_store, "j_bh_p2", "score_full", {"mode": "full", "model_version": "v2", "num_chunks": 1, "threshold": -15.0, "score_floor": -50.0}, pred_mod.run_predict_job)
    assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (3,)
    with t_store.get_sqlite_session() as s:
        mv2_after = s.get(ModelVersion, "v2")
        assert mv2_after is not None
        assert mv2_after.blocking_hash == bhash_b
        tr_mod.rollback_model_version(s, t_store, target_version="v1")

    assert t_store.read_config()["active_blocking_hash"] == bhash_a
    assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (1,)
    assert t_store.get_table_count("scored_pairs") == 1


def test_ensure_em_comparison_coverage_custom_output_column_name_synthesis(t_store: ProjectStore) -> None:
    """Verify _ensure_em_comparison_coverage extracts sql_condition columns before custom output_column_name during fallback synthesis."""
    custom_fn = {**_exact("fn"), "output_column_name": "custom_fn_alias"}
    comps = [custom_fn, _exact("sn"), _exact("dob")]
    rules = tr_mod._ensure_em_comparison_coverage(["l.sn = r.sn"], comps, [])
    assert rules == ["l.sn = r.sn", 'l."fn" = r."fn" AND l."dob" = r."dob"']

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE cust_em (unique_id INT, fn VARCHAR, sn VARCHAR, dob VARCHAR); INSERT INTO cust_em VALUES (1,'Ann','Lee','1990'),(2,'Ann','Kim','1990'),(3,'Bob','Lee','1985');")
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "cust_em"}], "link_mode": "dedupe_only", "blocking": ["l.sn = r.sn"], "comparisons": comps})
    _run_job(t_store, "j_cust_out", "train_em", {"kind": "em", "training_rules": ["l.sn = r.sn"]})
    with t_store.get_sqlite_session() as s:
        assert s.get(ModelVersion, "v1") is not None


def test_em_session_single_and_multi_rule_failures(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _run_em_sessions single-rule and all-rules ValueError guards vs partial-session success."""
    from types import SimpleNamespace

    monkeypatch.setattr(splink_training, "clamp_linker_probabilities", lambda _lnk: None)
    monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _raiser(RuntimeError("0 pairs")))

    ctx_f1 = JobContext("j_em_f1", "train_em", {}, t_store, threading.Event())
    with pytest.raises(ValueError, match=r"EM training failed on rule 'l\.fn = r\.fn'"):
        tr_mod._run_em_sessions(ctx_f1, SimpleNamespace(), ["l.fn = r.fn"], 1, 100, {})

    ctx_f2 = JobContext("j_em_f2", "train_em", {}, t_store, threading.Event())
    with pytest.raises(ValueError, match="All EM training sessions failed"):
        tr_mod._run_em_sessions(ctx_f2, SimpleNamespace(), ["l.fn = r.fn", "l.sn = r.sn"], 2, 100, {})

    calls = 0

    def _fail_first_succeed_second(_lnk: Any, **_kw: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("rule 1 empty")

    monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _fail_first_succeed_second)
    tr_mod._run_em_sessions(JobContext("j_em_f3", "train_em", {}, t_store, threading.Event()), SimpleNamespace(), ["l.fn = r.fn", "l.sn = r.sn"], 2, 100, {})
    assert calls == 2


def test_training_checkpoint_resume_and_save_model_idempotency(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_training_job resumes from u_estimation checkpoint and handles save_model cancellation without duplicate ModelVersion."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE res_em (unique_id INT, rec_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO res_em VALUES (1, 10, 'Alice', 'Smith'), (2, 20, 'Alice', 'Smith'), (3, 30, 'Bob', 'Jones')")
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "res_em"}], "link_mode": "dedupe_only", "blocking": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")]})
    params = {"kind": "em"}
    with t_store.get_sqlite_session() as s:
        s.add(Job(id="j_tr_res", kind="train_em", status="running", params_json=params))
        s.commit()

    orig_em_sessions = tr_mod._run_em_sessions
    monkeypatch.setattr(tr_mod, "_run_em_sessions", _raiser(JobCancelledException("stop before em")))
    ctx1 = JobContext("j_tr_res", "train_em", params, t_store, threading.Event())
    with pytest.raises(JobCancelledException, match="stop before em"):
        tr_mod.run_training_job(ctx1)
    ckpt_path = t_store.temp_dir / "train_ckpt_j_tr_res.json"
    assert ctx1.is_checkpoint_done("u_estimation", "0")
    assert not ctx1.is_checkpoint_done("em_training", "0")
    assert ckpt_path.is_file()

    saved_payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
    saved_payload["settings_dict"]["unique_id_column_name"] = ""
    ckpt_path.write_text(json.dumps(saved_payload), encoding="utf-8")
    monkeypatch.setattr(tr_mod, "_run_em_sessions", orig_em_sessions)
    monkeypatch.setattr(tr_mod, "estimate_u_using_random_sampling", _raiser(AssertionError("u_estimation must not re-run")))

    orig_save = tr_mod.save_model_version
    ev2 = threading.Event()

    def _save_then_cancel(*args: Any, **kwargs: Any) -> ModelVersion:
        mv = orig_save(*args, **kwargs)
        ev2.set()
        return mv

    monkeypatch.setattr(tr_mod, "save_model_version", _save_then_cancel)
    ctx2 = JobContext("j_tr_res", "train_em", params, t_store, ev2)
    with pytest.raises(JobCancelledException):
        tr_mod.run_training_job(ctx2)
    assert not ctx2.is_checkpoint_done("save_model", "0")

    monkeypatch.setattr(tr_mod, "save_model_version", _raiser(AssertionError("save_model_version must not re-run")))
    ctx3 = JobContext("j_tr_res", "train_em", params, t_store, threading.Event())
    orig_prog = ctx3.report_progress

    def _cancel_at_100(done: int, total: int, *a: Any, **kw: Any) -> None:
        if done == 100:
            raise JobCancelledException("stop at 100")
        orig_prog(done, total, *a, **kw)

    monkeypatch.setattr(ctx3, "report_progress", _cancel_at_100)
    with pytest.raises(JobCancelledException, match="stop at 100"):
        tr_mod.run_training_job(ctx3)
    assert ctx3.is_checkpoint_done("save_model", "0")

    ctx4 = JobContext("j_tr_res", "train_em", params, t_store, threading.Event())
    tr_mod.run_training_job(ctx4)
    assert not ckpt_path.exists()
    with t_store.get_sqlite_session() as s:
        assert [m.version for m in s.scalars(select(ModelVersion).order_by(ModelVersion.version)).all()] == ["v1"]


def test_training_resume_realigns_saved_unique_id_column_name(t_store: ProjectStore) -> None:
    """Verify resuming run_training_job with a distinct saved unique_id_column_name re-aligns views."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE res_em (unique_id INT, rec_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO res_em VALUES (1, 10, 'Alice', 'Smith'), (2, 20, 'Alice', 'Smith'), (3, 30, 'Bob', 'Jones')")
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "res_em"}], "link_mode": "dedupe_only", "blocking": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")]})
    with t_store.get_sqlite_session() as s:
        s.add_all([ModelVersion(version="v1", kind="em", applied=True), Job(id="j_tr_uid", kind="train_u", status="running", params_json={"kind": "u"})])
        s.commit()

    ctx_uid = JobContext("j_tr_uid", "train_u", {"kind": "u"}, t_store, threading.Event())
    for step in ("init", "prior", "u_estimation"):
        ctx_uid.record_checkpoint(step, "0", "", 0, 0)
    uid_ckpt = t_store.temp_dir / "train_ckpt_j_tr_uid.json"
    uid_ckpt.write_text(json.dumps({"settings_dict": {"link_type": "dedupe_only", "unique_id_column_name": "rec_id", "blocking_rules_to_generate_predictions": ["l.sn = r.sn"], "comparisons": [_exact("sn")]}}), encoding="utf-8")
    tr_mod.run_training_job(ctx_uid)
    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        assert mv2.settings_json["unique_id_column_name"] == "rec_id"


def test_run_training_job_resume_array_blocking_hash(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify resuming run_training_job from u_estimation or em_training hashes pre-Splink array blocking rules."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE arr_tr (unique_id INT, tags VARCHAR[], fn VARCHAR, sn VARCHAR); INSERT INTO arr_tr VALUES (1, ['a','b'], 'Alice', 'Smith'), (2, ['a'], 'Alice', 'Smith'), (3, ['c'], 'Bob', 'Jones')")
    raw_blocking: list[Any] = [{"rule_sql": "ARRAY_HAS_ANY(l.tags, r.tags)", "arrays_to_explode": ["tags"]}, "l.sn = r.sn"]
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "arr_tr"}], "link_mode": "dedupe_only", "blocking": raw_blocking, "comparisons": [_exact("sn"), _exact("fn")]})
    expected_bhash = pred_mod.compute_blocking_hash(con, {"arr_tr": "arr_tr"}, [b for r in raw_blocking for b in bc.expand_blocking_rule(r)])

    with t_store.get_sqlite_session() as s:
        s.add_all([Job(id="j_arr_u", kind="train_em", status="running", params_json={"kind": "em"}), Job(id="j_arr_em", kind="train_em", status="running", params_json={"kind": "em"})])
        s.commit()

    orig_em = tr_mod._run_em_sessions
    monkeypatch.setattr(tr_mod, "_run_em_sessions", _raiser(JobCancelledException("pause after u")))
    ctx_u1 = JobContext("j_arr_u", "train_em", {"kind": "em"}, t_store, threading.Event())
    with pytest.raises(JobCancelledException, match="pause after u"):
        tr_mod.run_training_job(ctx_u1)
    ckpt_u = json.loads((t_store.temp_dir / "train_ckpt_j_arr_u.json").read_text(encoding="utf-8"))
    assert "ARRAY_HAS_ANY" not in json.dumps(ckpt_u["settings_dict"]["blocking_rules_to_generate_predictions"])

    monkeypatch.setattr(tr_mod, "_run_em_sessions", orig_em)
    tr_mod.run_training_job(JobContext("j_arr_u", "train_em", {"kind": "em"}, t_store, threading.Event()))

    monkeypatch.setattr(tr_mod, "save_model_version", _raiser(JobCancelledException("pause after em")))
    ctx_em1 = JobContext("j_arr_em", "train_em", {"kind": "em"}, t_store, threading.Event())
    with pytest.raises(JobCancelledException, match="pause after em"):
        tr_mod.run_training_job(ctx_em1)
    monkeypatch.undo()
    tr_mod.run_training_job(JobContext("j_arr_em", "train_em", {"kind": "em"}, t_store, threading.Event()))

    with t_store.get_sqlite_session() as s:
        mv1 = s.get(ModelVersion, "v1")
        mv2 = s.get(ModelVersion, "v2")
        assert mv1 is not None
        assert mv1.blocking_hash == expected_bhash
        assert mv2 is not None
        assert mv2.blocking_hash == expected_bhash


@pytest.mark.asyncio
async def test_training_tf_materialization_session_charts_and_chart_column_param(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify TF parquet materialization, session_charts.json persistence, training option flags, and charts ?column= routing."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_tf_tr (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_tf_tr VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Smith'), (3, 'Bob', 'Smith'), (4, 'Alice', 'Jones'), (5, 'Cara', 'Jones'), (6, 'Cara', 'Brown')"
    )
    fn_tf = cast("dict[str, Any]", cast("Any", cl.ExactMatch("fn").configure(term_frequency_adjustments=True).get_comparison("duckdb")).as_dict())
    sn_tf = cast("dict[str, Any]", cast("Any", cl.ExactMatch("sn").configure(term_frequency_adjustments=True).get_comparison("duckdb")).as_dict())
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "tf_tr"}], "link_mode": "dedupe_only", "blocking": ["l.sn = r.sn", "l.fn = r.fn"], "comparisons": [fn_tf, sn_tf], "seed": 42})

    _run_job(temp_project_store, "j_tf_sess", "train_em", {"kind": "em", "max_iterations": 8, "record_sample_proportion": 1.0, "fix_u_probabilities": False, "estimate_without_term_frequencies": False, "materialize_tf_tables": True})

    assert (temp_project_store.cache_dir / "tf_fn.parquet").is_file()
    assert (temp_project_store.cache_dir / "tf_sn.parquet").is_file()
    assert su.table_exists(con, "tf_fn")
    assert su.table_exists(con, "tf_sn")

    sc_path = temp_project_store.models_dir / "v1" / "session_charts.json"
    assert sc_path.is_file()
    sc_data = json.loads(sc_path.read_text(encoding="utf-8"))
    assert isinstance(sc_data.get("parameter_estimate_comparisons_chart"), dict)
    assert len(sc_data["parameter_estimate_comparisons_chart"].get("data", {}).get("values", [])) > 0
    assert isinstance(sc_data.get("sessions"), list)
    assert len(sc_data["sessions"]) >= 1
    assert "m_u_values_interactive_history_chart" in sc_data["sessions"][0]
    assert "match_weights_interactive_history_chart" in sc_data["sessions"][0]
    assert "probability_two_random_records_match_iteration_chart" in sc_data["sessions"][0]

    r_pec = await client.get("/api/v1/charts/parameter_estimate_comparisons", params={"model_version": "v1"})
    assert r_pec.status_code == 200
    assert r_pec.json()["spec"] == sc_data["parameter_estimate_comparisons_chart"]

    r_tf_sn = await client.get("/api/v1/charts/tf_adjustment", params={"model_version": "v1", "column": "sn"})
    assert r_tf_sn.status_code == 200
    assert isinstance(r_tf_sn.json()["spec"], dict)
    r_tf_bad = await client.get("/api/v1/charts/tf_adjustment", params={"model_version": "v1", "column": "nonexistent_col"})
    assert r_tf_bad.status_code == 409
    assert r_tf_bad.json()["code"] == "TF_COLUMN_NOT_CONFIGURED"


@pytest.mark.asyncio
async def test_stage2_v2_auto_activates_with_2_4_cutoff_while_round_retrain_stays_unapplied(client: AsyncClient, t_store: ProjectStore) -> None:
    """Verify Stage 2 v2+ training activates immediately with threshold_weight=2.4 while review-round retrain stays unapplied."""
    from fused_engine.storage.models import ReviewRound

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_v2_act (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_v2_act VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Smith'), (3, 'Bob', 'Jones'), (4, 'Bob', 'Brown')")
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "v2_act"}], "link_mode": "dedupe_only", "blocking": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")], "seed": 42})

    _run_job(t_store, "j_tr_v1", "train_em", {"kind": "em", "seed": 42})
    _run_job(t_store, "j_tr_v2", "train_em", {"kind": "em", "seed": 99})

    with t_store.get_sqlite_session() as s:
        v1 = s.get(ModelVersion, "v1")
        v2 = s.get(ModelVersion, "v2")
        assert v1 is not None
        assert v2 is not None
        assert v1.applied is False
        assert v2.applied is True
        assert v1.threshold_weight == pytest.approx(2.4)
        assert v2.threshold_weight == pytest.approx(2.4)
        assert t_store.read_config().get("active_model_version") == "v2"

        s.add_all([LabelSet(id="ls_rnd_gate", name="RoundGate", kind="human"), ReviewRound(id="rr_gate", label_set_id="ls_rnd_gate", model_in_version="v2", status="ready_to_retrain")])
        s.flush()
        s.add_all([_lbl("lg1", "ls_rnd_gate", "1", "2", 1.0, "v2_act"), _lbl("lg2", "ls_rnd_gate", "3", "4", 0.0, "v2_act")])
        s.commit()

    _run_job(t_store, "j_rt_v3", "retrain_round", {"kind": "retrain_round", "label_set_id": "ls_rnd_gate", "round_id": "rr_gate"}, tr_mod.run_retrain_round_job)
    with t_store.get_sqlite_session() as s:
        v2_mid = s.get(ModelVersion, "v2")
        v3_mid = s.get(ModelVersion, "v3")
        assert v2_mid is not None
        assert v3_mid is not None
        assert v2_mid.applied is True
        assert v3_mid.applied is False
        assert t_store.read_config().get("active_model_version") == "v2"
    del client


def test_finish_job_invalidates_downstream_only_when_applied(t_store: ProjectStore) -> None:
    """Verify _finish_job marks downstream stages stale when applied=True and preserves them when applied=False."""
    from fused_engine.storage.models import ReviewRound

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_st (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_st VALUES (1,'Alice','Smith'),(2,'Alice','Smith'),(3,'Bob','Jones'),(4,'Bob','Brown')")
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "st"}], "link_mode": "dedupe_only", "blocking": ["l.sn = r.sn"], "comparisons": [_exact("sn"), _exact("fn")]})

    _run_job(t_store, "j_st_em1", "train_em", {"kind": "em"})
    for stg in ("predict", "review", "dashboard", "outputs", "export"):
        t_store.mark_stage_done(stg)

    with t_store.get_sqlite_session() as s:
        s.add_all([LabelSet(id="ls_st", name="StLS", kind="human"), ReviewRound(id="rr_st", label_set_id="ls_st", model_in_version="v1", status="ready_to_retrain")])
        s.flush()
        s.add_all([_lbl("lst1", "ls_st", "1", "2", 1.0, "st"), _lbl("lst2", "ls_st", "3", "4", 0.0, "st")])
        s.commit()

    _run_job(t_store, "j_st_rt_unapp", "retrain_round", {"kind": "retrain_round", "label_set_id": "ls_st", "round_id": "rr_st"}, tr_mod.run_retrain_round_job)
    state_unapp = t_store.get_stage_state()
    assert state_unapp["predict"]["status"] == "done"
    assert state_unapp["dashboard"]["status"] == "done"
    assert state_unapp["outputs"]["status"] == "done"
    assert state_unapp["export"]["status"] == "done"

    _run_job(t_store, "j_st_rt_app", "retrain_round", {"kind": "retrain_round", "label_set_id": "ls_st"}, tr_mod.run_retrain_round_job)
    state_app = t_store.get_stage_state()
    assert state_app["training"]["status"] == "done"
    assert state_app["predict"]["status"] == "stale"
    assert state_app["dashboard"]["status"] == "stale"
    assert state_app["outputs"]["status"] == "stale"
    assert state_app["export"]["status"] == "stale"


def test_unsupervised_empty_metrics_param_diffs_shorthand_tf_em_probe_and_clamp_guards(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unsupervised metrics={} (#4-partA), unrounded parameter diffs (#12), shorthand TF override (#23), p_hat probe (#28), and NaN/bool clamp (#39)."""
    # Arrange
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE prb_src AS SELECT i AS unique_id, 'same' AS fn, ('s' || (i % 5)) AS sn FROM range(1, 101) t(i);")
    shorthand_cmps = [{"comparison_type": "ExactMatch", "column_name": "fn"}, {"comparison_type": "ExactMatch", "column_name": "sn"}]
    t_store.write_config({**t_store.read_config(), "sources": [{"name": "prb_src"}], "link_mode": "dedupe_only", "blocking": ["l.fn = r.fn"], "comparisons": shorthand_cmps})

    em_calls: list[dict[str, Any]] = []
    orig_em = tr_mod.estimate_parameters_using_expectation_maximisation

    def _spy_em(linker: Any, **kw: Any) -> Any:
        em_calls.append(dict(kw))
        return orig_em(linker, **kw)

    monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _spy_em)

    left_s = {"comparisons": [{"output_column_name": "fn", "comparison_levels": [{"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.95, "u_probability": 1.0e-6}]}]}
    right_s = {"probability_two_random_records_match": 0.01, "comparisons": [{"output_column_name": "fn", "comparison_levels": [{"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.95, "u_probability": 1.49e-6}]}]}
    nan_settings: dict[str, Any] = {"probability_two_random_records_match": float("nan"), "comparisons": [{"comparison_levels": [{"sql_condition": "ELSE", "m_probability": True, "u_probability": float("inf")}]}]}

    # Act
    _run_job(t_store, "j_prb_em", "train_em", {"kind": "em", "record_sample_proportion": 0.2, "tf_adjustment_columns": ["fn"]})
    diffs = tr_mod.compute_model_parameter_diffs(left_s, right_s)
    clamped = tr_mod._clamp_settings_probabilities(nan_settings)

    # Assert
    with t_store.get_sqlite_session() as s:
        mv1 = s.get(ModelVersion, "v1")
        assert mv1 is not None
        assert mv1.metrics_json == {}
        fn_lvls = mv1.settings_json["comparisons"][0]["comparison_levels"]
        assert any(lv.get("tf_adjustment_column") == "fn" for lv in fn_lvls)

    assert len(em_calls) >= 1
    assert em_calls[0]["max_pairs"] is not None
    assert 1 <= int(em_calls[0]["max_pairs"]) < 4950

    assert diffs["probability_two_random_records_match"] == {"left": 0.0001, "right": 0.01, "delta": pytest.approx(0.0099)}
    lv_diff = diffs["comparisons"][0]["levels"][0]
    assert lv_diff["weight_left"] == pytest.approx(19.8576)
    assert lv_diff["weight_right"] == pytest.approx(19.2823)
    assert lv_diff["weight_delta"] == pytest.approx(-0.5753)
    assert lv_diff["u_delta"] == pytest.approx(4.9e-7)
    assert lv_diff["changed"] is True

    assert clamped.get("probability_two_random_records_match") != pytest.approx(1.0 - 1e-9)
    assert clamped["comparisons"][0]["comparison_levels"][0].get("m_probability") != pytest.approx(1.0 - 1e-6)
    assert clamped["comparisons"][0]["comparison_levels"][0].get("u_probability") != pytest.approx(1.0 - 1e-6)
