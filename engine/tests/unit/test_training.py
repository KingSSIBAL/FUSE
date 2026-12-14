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
    con.execute(
        "CREATE TABLE sc (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO sc VALUES (1,'f','x'),(2,'f','y'),(3,'g','x')"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "sc"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.fn = r.fn"],
            "comparisons": [_exact("fn"), _exact("sn")],
        }
    )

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
    lnk = create_splink_linker(
        con,
        {"sc": "sc"},
        {"link_type": "dedupe_only", "comparisons": [_exact("fn")]},
        t_store.temp_dir,
        validate_settings=False,
    )
    ctx_big = JobContext("j_big", "train_em", {}, t_store, threading.Event())
    tr_mod._run_em_sessions(ctx_big, lnk, ["l.fn = r.fn"], 1, 1_000_000, {})
    assert calls[0]["max_pairs"] == 1_000_000
    assert calls[0]["record_sample_proportion"] == pytest.approx(0.5)


def test_training_and_retrain_cleanup_splink_tables_and_close_cursor(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_training_job and run_retrain_round_job drop Splink/label tables and close cursors on success and failure."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE sc_cln (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO sc_cln VALUES (1,'Alice','Smith'),(2,'Bob','Smith')"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "sc_cln"}],
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )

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
    leftover = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'"
        ).fetchall()
    ]
    assert leftover == []

    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_fail", name="Fail", kind="human"))
        s.flush()
        s.add(_lbl("lf1", "ls_fail", "1", "2", 1.0, "sc_cln"))
        s.commit()

    prev_cnt = len(cursors)
    monkeypatch.setattr(tr_mod, "estimate_m_from_pairwise_labels", _raiser(RuntimeError("m fail")))
    with pytest.raises(RuntimeError, match="m fail"):
        _run_job(
            t_store,
            "j_cln_rt_fail",
            "train_retrain_round",
            {"kind": "retrain_round", "label_set_id": "ls_fail"},
            tr_mod.run_retrain_round_job,
        )
    assert len(cursors) > prev_cnt
    for c in cursors[prev_cnt:]:
        with pytest.raises(duckdb.ConnectionException):
            c.execute("SELECT 1")
    leftover_after_fail = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_labels_%'"
        ).fetchall()
    ]
    assert leftover_after_fail == []


@pytest.mark.asyncio
async def test_training_router_seed_canonical_lookup_and_tables_cache(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify submit_training validates before persisting seed, _switch_model handles canonical IDs/HTTP 400, and charts+tables caches invalidate."""
    temp_project_store.write_config({**temp_project_store.read_config(), "seed": 111})
    bad_res = await client.post(
        "/api/v1/training/run", json={"kind": "retrain_round", "label_set_id": "nonexistent_ls", "seed": 999}
    )
    assert bad_res.status_code == 400
    assert temp_project_store.read_config()["seed"] == 111

    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=False),
                ModelVersion(version="v2", parent_version="v1", kind="labels", applied=True),
            ]
        )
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
    """Verify _activate_target runs hydrate_views() before update_table_count('scored_pairs', ...) so fresh count survives."""
    con = t_store.get_duckdb_connection()
    bhash = "bhash_act"
    t_store.write_config({**t_store.read_config(), "active_blocking_hash": bhash})
    for ver, nrows in (("v1", 3), ("v2", 5)):
        sdir = t_store.pairs_dir / bhash / "scored" / ver
        sdir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "unique_id_l": list(range(nrows)),
                    "unique_id_r": list(range(10, 10 + nrows)),
                    "match_weight": [1.0] * nrows,
                }
            ),
            sdir / "scored_slice_1_part_1.parquet",
        )

    with t_store.get_sqlite_session() as s:
        mv1 = ModelVersion(
            version="v1", kind="em", blocking_hash=bhash, applied=False, settings_json={"comparisons": []}
        )
        mv2 = ModelVersion(
            version="v2",
            parent_version="v1",
            kind="labels",
            blocking_hash=bhash,
            applied=True,
            settings_json={"comparisons": []},
        )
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

        mv3 = ModelVersion(
            version="v3",
            parent_version="v2",
            kind="labels",
            blocking_hash=bhash,
            applied=False,
            settings_json={"comparisons": []},
        )
        s.add(mv3)
        s.commit()
        tr_mod._activate_target(s, t_store, mv3)
        assert t_store.get_table_count("scored_pairs") is None
        assert "scored_pairs" not in t_store.get_table_counts()


@pytest.mark.parametrize(("disk_ver", "active_ver"), [("v1", "v0001"), ("v0001", "v1")])
def test_sync_activated_store_matches_padded_and_unpadded_versions(
    disk_ver: str, active_ver: str, tmp_path: Path
) -> None:
    """Verify _sync_activated_store resolves v1 <-> v0001 padding alongside v2 on disk."""
    with ProjectStore(tmp_path / f"pad_act_{disk_ver}_{active_ver}") as st:
        st.initialize_layout("PadActivate")
        bhash = "bhash_pad_act"
        st.write_config({**st.read_config(), "active_blocking_hash": bhash})
        for ver, nrows in ((disk_ver, 3), ("v2", 5)):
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

        with st.get_sqlite_session() as s:
            mv1 = ModelVersion(
                version=active_ver, kind="em", blocking_hash=bhash, applied=False, settings_json={"comparisons": []}
            )
            mv2 = ModelVersion(
                version="v2",
                parent_version=active_ver,
                kind="labels",
                blocking_hash=bhash,
                applied=True,
                settings_json={"comparisons": []},
            )
            s.add_all([mv1, mv2])
            s.commit()

            tr_mod._activate_target(s, st, mv1)
            assert st.get_table_count("scored_pairs") == 3
            assert st.get_table_counts().get("scored_pairs") == 3
            assert st.get_duckdb_connection().execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (3,)


def _train_initial_blocking_hash_with_flaky_uow(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> tuple[duckdb.DuckDBPyConnection, list[str], str, str]:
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
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "bh"}],
            "link_mode": "dedupe_only",
            "blocking": rule_a,
            "comparisons": [_exact("sn"), _exact("fn")],
            "seed": 42,
        }
    )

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
    assert (
        json.loads((t_store.models_dir / "v1" / "manifest.json").read_text(encoding="utf-8"))["blocking_hash"]
        == bhash_a
    )
    assert (t_store.models_dir / "v1" / "settings.json").is_file()
    assert not (t_store.models_dir / "v1" / "model.json").exists()
    return con, rule_b, bhash_a, bhash_b


def test_model_version_blocking_hash_sync_uow_retry_and_artifacts(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify training/retrain/predict sync blocking_hash, _activate_target hydrates target blocking_hash, save_model_version retries locks, and omits model.json."""
    con, rule_b, bhash_a, bhash_b = _train_initial_blocking_hash_with_flaky_uow(t_store, monkeypatch)

    _run_job(
        t_store,
        "j_bh_p1",
        "score_full",
        {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0, "score_floor": -15.0},
        pred_mod.run_predict_job,
    )
    assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (1,)

    t_store.write_config({**t_store.read_config(), "blocking": rule_b})
    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_bh", name="BH", kind="human"))
        s.flush()
        s.add_all([_lbl("lbh1", "ls_bh", "4", "3", 1.0, "bh"), _lbl("lbh2", "ls_bh", "5", "1", 0.0, "bh")])
        s.commit()
    _run_job(
        t_store,
        "j_bh_rt",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_bh"},
        tr_mod.run_retrain_round_job,
    )

    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        assert mv2.blocking_hash == bhash_b
        mv2.blocking_hash = "initial"
        s.commit()
    assert (
        json.loads((t_store.models_dir / "v2" / "manifest.json").read_text(encoding="utf-8"))["blocking_hash"]
        == bhash_b
    )
    assert not (t_store.models_dir / "v2" / "model.json").exists()
    assert t_store.read_config()["active_blocking_hash"] == bhash_a

    _run_job(
        t_store,
        "j_bh_p2",
        "score_full",
        {"mode": "full", "model_version": "v2", "num_chunks": 1, "threshold": -15.0, "score_floor": -50.0},
        pred_mod.run_predict_job,
    )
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
    con.execute(
        "CREATE TABLE cust_em (unique_id INT, fn VARCHAR, sn VARCHAR, dob VARCHAR); INSERT INTO cust_em VALUES (1,'Ann','Lee','1990'),(2,'Ann','Kim','1990'),(3,'Bob','Lee','1985');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "cust_em"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": comps,
        }
    )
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
    tr_mod._run_em_sessions(
        JobContext("j_em_f3", "train_em", {}, t_store, threading.Event()),
        SimpleNamespace(),
        ["l.fn = r.fn", "l.sn = r.sn"],
        2,
        100,
        {},
    )
    assert calls == 2


def test_training_checkpoint_resume_and_save_model_idempotency(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_training_job resumes from u_estimation checkpoint and handles save_model cancellation without duplicate ModelVersion."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE res_em (unique_id INT, rec_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO res_em VALUES (1, 10, 'Alice', 'Smith'), (2, 20, 'Alice', 'Smith'), (3, 30, 'Bob', 'Jones')"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "res_em"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )
    params = {"kind": "em"}
    with t_store.get_sqlite_session() as s:
        s.add(Job(id="j_tr_res", kind="train_em", status="running", params_json=params))
        s.commit()

    orig_em_sessions = tr_mod._run_em_sessions
    monkeypatch.setattr(tr_mod, "_run_em_sessions", _raiser(JobCancelledException("stop before em")))
    ctx1 = JobContext("j_tr_res", "train_em", params, t_store, threading.Event())
    with pytest.raises(JobCancelledException, match="stop before em"):
        tr_mod.run_training_job(ctx1)
    ckpt_path = t_store.cache_dir / "checkpoints" / "train_ckpt_j_tr_res.json"
    assert ctx1.is_checkpoint_done("u_estimation", "0")
    assert not ctx1.is_checkpoint_done("em_training", "0")
    assert ckpt_path.is_file()

    saved_payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
    saved_payload["settings_dict"]["unique_id_column_name"] = ""
    ckpt_path.write_text(json.dumps(saved_payload), encoding="utf-8")
    monkeypatch.setattr(tr_mod, "_run_em_sessions", orig_em_sessions)
    monkeypatch.setattr(
        tr_mod, "estimate_u_using_random_sampling", _raiser(AssertionError("u_estimation must not re-run"))
    )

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
    con.execute(
        "CREATE TABLE res_em (unique_id INT, rec_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO res_em VALUES (1, 10, 'Alice', 'Smith'), (2, 20, 'Alice', 'Smith'), (3, 30, 'Bob', 'Jones')"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "res_em"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=True),
                Job(id="j_tr_uid", kind="train_u", status="running", params_json={"kind": "u"}),
            ]
        )
        s.commit()

    ctx_uid = JobContext("j_tr_uid", "train_u", {"kind": "u"}, t_store, threading.Event())
    for step in ("init", "prior", "u_estimation"):
        ctx_uid.record_checkpoint(step, "0", "", 0, 0)
    uid_ckpt = t_store.cache_dir / "checkpoints" / "train_ckpt_j_tr_uid.json"
    uid_ckpt.parent.mkdir(parents=True, exist_ok=True)
    uid_ckpt.write_text(
        json.dumps(
            {
                "settings_dict": {
                    "link_type": "dedupe_only",
                    "unique_id_column_name": "rec_id",
                    "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
                    "comparisons": [_exact("sn")],
                }
            }
        ),
        encoding="utf-8",
    )
    tr_mod.run_training_job(ctx_uid)
    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        assert mv2.settings_json["unique_id_column_name"] == "rec_id"


def test_run_training_job_resume_array_blocking_hash(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify resuming run_training_job from u_estimation or em_training hashes pre-Splink array blocking rules."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE arr_tr (unique_id INT, tags VARCHAR[], fn VARCHAR, sn VARCHAR); INSERT INTO arr_tr VALUES (1, ['a','b'], 'Alice', 'Smith'), (2, ['a'], 'Alice', 'Smith'), (3, ['c'], 'Bob', 'Jones')"
    )
    raw_blocking: list[Any] = [
        {"rule_sql": "ARRAY_HAS_ANY(l.tags, r.tags)", "arrays_to_explode": ["tags"]},
        "l.sn = r.sn",
    ]
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "arr_tr"}],
            "link_mode": "dedupe_only",
            "blocking": raw_blocking,
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )
    expected_bhash = pred_mod.compute_blocking_hash(
        con, {"arr_tr": "arr_tr"}, [b for r in raw_blocking for b in bc.expand_blocking_rule(r)]
    )

    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                Job(id="j_arr_u", kind="train_em", status="running", params_json={"kind": "em"}),
                Job(id="j_arr_em", kind="train_em", status="running", params_json={"kind": "em"}),
            ]
        )
        s.commit()

    orig_em = tr_mod._run_em_sessions
    monkeypatch.setattr(tr_mod, "_run_em_sessions", _raiser(JobCancelledException("pause after u")))
    ctx_u1 = JobContext("j_arr_u", "train_em", {"kind": "em"}, t_store, threading.Event())
    with pytest.raises(JobCancelledException, match="pause after u"):
        tr_mod.run_training_job(ctx_u1)
    ckpt_u = json.loads((t_store.cache_dir / "checkpoints" / "train_ckpt_j_arr_u.json").read_text(encoding="utf-8"))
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
async def test_training_tf_materialization_session_charts_and_chart_column_param(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify TF parquet materialization, session_charts.json persistence, training option flags, and charts ?column= routing."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_tf_tr (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_tf_tr VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Smith'), (3, 'Bob', 'Smith'), (4, 'Alice', 'Jones'), (5, 'Cara', 'Jones'), (6, 'Cara', 'Brown')"
    )
    fn_tf = cast(
        "dict[str, Any]",
        cast("Any", cl.ExactMatch("fn").configure(term_frequency_adjustments=True).get_comparison("duckdb")).as_dict(),
    )
    sn_tf = cast(
        "dict[str, Any]",
        cast("Any", cl.ExactMatch("sn").configure(term_frequency_adjustments=True).get_comparison("duckdb")).as_dict(),
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "tf_tr"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn", "l.fn = r.fn"],
            "comparisons": [fn_tf, sn_tf],
            "seed": 42,
        }
    )

    _run_job(
        temp_project_store,
        "j_tf_sess",
        "train_em",
        {
            "kind": "em",
            "max_iterations": 8,
            "record_sample_proportion": 1.0,
            "fix_u_probabilities": False,
            "estimate_without_term_frequencies": False,
            "materialize_tf_tables": True,
        },
    )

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
    r_tf_bad = await client.get(
        "/api/v1/charts/tf_adjustment", params={"model_version": "v1", "column": "nonexistent_col"}
    )
    assert r_tf_bad.status_code == 409
    assert r_tf_bad.json()["code"] == "TF_COLUMN_NOT_CONFIGURED"


@pytest.mark.asyncio
async def test_stage2_v2_auto_activates_with_2_4_cutoff_while_round_retrain_stays_unapplied(
    client: AsyncClient, t_store: ProjectStore
) -> None:
    """Verify Stage 2 v2+ training activates immediately with threshold_weight=2.4 while review-round retrain stays unapplied."""
    from fused_engine.storage.models import ReviewRound

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_v2_act (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_v2_act VALUES (1, 'Alice', 'Smith'), (2, 'Alice', 'Smith'), (3, 'Bob', 'Jones'), (4, 'Bob', 'Brown')"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "v2_act"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
            "seed": 42,
        }
    )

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

        s.add_all(
            [
                LabelSet(id="ls_rnd_gate", name="RoundGate", kind="human"),
                ReviewRound(id="rr_gate", label_set_id="ls_rnd_gate", model_in_version="v2", status="ready_to_retrain"),
            ]
        )
        s.flush()
        s.add_all(
            [_lbl("lg1", "ls_rnd_gate", "1", "2", 1.0, "v2_act"), _lbl("lg2", "ls_rnd_gate", "3", "4", 0.0, "v2_act")]
        )
        s.commit()

    _run_job(
        t_store,
        "j_rt_v3",
        "retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_rnd_gate", "round_id": "rr_gate"},
        tr_mod.run_retrain_round_job,
    )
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
    con.execute(
        "CREATE TABLE src_st (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_st VALUES (1,'Alice','Smith'),(2,'Alice','Smith'),(3,'Bob','Jones'),(4,'Bob','Brown')"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "st"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )

    _run_job(t_store, "j_st_em1", "train_em", {"kind": "em"})
    for stg in ("predict", "review", "dashboard", "outputs", "export"):
        t_store.mark_stage_done(stg)

    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_st", name="StLS", kind="human"),
                ReviewRound(id="rr_st", label_set_id="ls_st", model_in_version="v1", status="ready_to_retrain"),
            ]
        )
        s.flush()
        s.add_all([_lbl("lst1", "ls_st", "1", "2", 1.0, "st"), _lbl("lst2", "ls_st", "3", "4", 0.0, "st")])
        s.commit()

    _run_job(
        t_store,
        "j_st_rt_unapp",
        "retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_st", "round_id": "rr_st"},
        tr_mod.run_retrain_round_job,
    )
    state_unapp = t_store.get_stage_state()
    assert state_unapp["predict"]["status"] == "done"
    assert state_unapp["dashboard"]["status"] == "done"
    assert state_unapp["outputs"]["status"] == "done"
    assert state_unapp["export"]["status"] == "done"

    _run_job(
        t_store,
        "j_st_rt_app",
        "retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_st"},
        tr_mod.run_retrain_round_job,
    )
    state_app = t_store.get_stage_state()
    assert state_app["training"]["status"] == "done"
    assert state_app["predict"]["status"] == "stale"
    assert state_app["dashboard"]["status"] == "stale"
    assert state_app["outputs"]["status"] == "stale"
    assert state_app["export"]["status"] == "stale"


def test_unsupervised_empty_metrics_param_diffs_shorthand_tf_em_probe_and_clamp_guards(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unsupervised metrics={} (#4-partA), unrounded parameter diffs (#12), shorthand TF override (#23), p_hat probe (#28), and NaN/bool clamp (#39)."""
    # Arrange
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE prb_src AS SELECT i AS unique_id, 'same' AS fn, ('s' || (i % 5)) AS sn FROM range(1, 101) t(i);"
    )
    shorthand_cmps = [
        {"comparison_type": "ExactMatch", "column_name": "fn"},
        {"comparison_type": "ExactMatch", "column_name": "sn"},
    ]
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "prb_src"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.fn = r.fn"],
            "comparisons": shorthand_cmps,
        }
    )

    em_calls: list[dict[str, Any]] = []
    orig_em = tr_mod.estimate_parameters_using_expectation_maximisation

    def _spy_em(linker: Any, **kw: Any) -> Any:
        em_calls.append(dict(kw))
        return orig_em(linker, **kw)

    monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _spy_em)

    left_s = {
        "comparisons": [
            {
                "output_column_name": "fn",
                "comparison_levels": [
                    {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.95, "u_probability": 1.0e-6}
                ],
            }
        ]
    }
    right_s = {
        "probability_two_random_records_match": 0.01,
        "comparisons": [
            {
                "output_column_name": "fn",
                "comparison_levels": [
                    {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.95, "u_probability": 1.49e-6}
                ],
            }
        ],
    }
    nan_settings: dict[str, Any] = {
        "probability_two_random_records_match": float("nan"),
        "comparisons": [
            {"comparison_levels": [{"sql_condition": "ELSE", "m_probability": True, "u_probability": float("inf")}]}
        ],
    }

    # Act
    _run_job(
        t_store,
        "j_prb_em",
        "train_em",
        {"kind": "em", "record_sample_proportion": 0.2, "tf_adjustment_columns": ["fn"]},
    )
    diffs = tr_mod.compute_model_parameter_diffs(left_s, right_s)
    clamped = tr_mod._clamp_settings_probabilities(nan_settings)

    # Assert
    with t_store.get_sqlite_session() as s:
        mv1 = s.get(ModelVersion, "v1")
        assert mv1 is not None
        assert set(mv1.metrics_json) == {"bayes_factor_monotonicity"}
        assert mv1.metrics_json["bayes_factor_monotonicity"]["is_monotonic"] is True
        fn_lvls = mv1.settings_json["comparisons"][0]["comparison_levels"]
        assert any(lv.get("tf_adjustment_column") == "fn" for lv in fn_lvls)

    assert len(em_calls) >= 1
    assert em_calls[0]["max_pairs"] is not None
    assert 1 <= int(em_calls[0]["max_pairs"]) < 4950

    assert diffs["probability_two_random_records_match"] == {
        "left": 0.0001,
        "right": 0.01,
        "delta": pytest.approx(0.0099),
    }
    lv_diff = diffs["comparisons"][0]["levels"][0]
    assert lv_diff["weight_left"] == pytest.approx(19.8576)
    assert lv_diff["weight_right"] == pytest.approx(19.2823)
    assert lv_diff["weight_delta"] == pytest.approx(-0.5753)
    assert lv_diff["u_delta"] == pytest.approx(4.9e-7)
    assert lv_diff["changed"] is True

    assert clamped.get("probability_two_random_records_match") != pytest.approx(1.0 - 1e-9)
    assert clamped["comparisons"][0]["comparison_levels"][0].get("m_probability") != pytest.approx(1.0 - 1e-6)
    assert clamped["comparisons"][0]["comparison_levels"][0].get("u_probability") != pytest.approx(1.0 - 1e-6)


def test_holdout_benchmark_job_discovery_seen_pair_tokens_and_quarantine(t_store: ProjectStore) -> None:
    """Verify run_holdout_benchmark_job, discover_holdout_pair_files, seen-pair token parsing, and holdout quarantine 409."""
    from fused_engine.errors import FuseProblemError
    from fused_engine.storage.models import ReviewRound

    # Arrange
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_ho (unique_id VARCHAR, fn VARCHAR, sn VARCHAR);")
    rows = [(f"u{i}", f"F{i % 4}", f"S{i % 3}") for i in range(1, 21)]
    con.executemany("INSERT INTO src_ho VALUES (?, ?, ?)", rows)
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "ho"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
            "seed": 42,
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [LabelSet(id="ls_ho", name="Holdout", kind="holdout"), LabelSet(id="ls_hu", name="Human", kind="human")]
        )
        s.commit()

    # Act: auto-trains EM v1 + scores + creates first holdout round
    _run_job(
        t_store,
        "j_ho_bench",
        "holdout_benchmark",
        {"label_set_id": "ls_ho", "n_per_band": 5, "seed": 42},
        tr_mod.run_holdout_benchmark_job,
    )
    with t_store.get_sqlite_session() as s:
        mv = s.scalar(select(ModelVersion))
        first_rr = s.scalar(select(ReviewRound).where(ReviewRound.label_set_id == "ls_ho"))
        assert mv is not None
        assert first_rr is not None
        first_rr_id = first_rr.id
        s.add(
            Label(
                id="lh1",
                label_set_id="ls_hu",
                uid_l="u1",
                src_l="ho",
                uid_r="u4",
                src_r="ho",
                clerical_match_score=1.0,
                reviewer="r",
                queue_source="uncertain",
            )
        )
        s.add(
            ReviewRound(
                id="rr_hu_toks",
                label_set_id="ls_hu",
                model_in_version=mv.version,
                status="completed",
                record_ids_json=["ho:::u2:::ho:::u5", "ho:u3:ho:u6", "u7:u8", "ho:a:b:ho:c:d", "ho:bad", "x:y:z:w"],
            )
        )
        s.commit()

    # Second run aborts stale in_progress holdout round and exercises seen-pair token parsing
    _run_job(
        t_store,
        "j_ho_bench2",
        "holdout_benchmark",
        {"label_set_id": "ls_ho", "n_per_band": 5, "seed": 43},
        tr_mod.run_holdout_benchmark_job,
    )
    with t_store.get_sqlite_session() as s:
        mv = s.scalar(select(ModelVersion))
        stale = s.get(ReviewRound, first_rr_id)
        rounds = s.scalars(
            select(ReviewRound).where(ReviewRound.label_set_id == "ls_ho", ReviewRound.status == "in_progress")
        ).all()
        assert mv is not None
        assert stale is not None
        assert stale.status == "aborted"
        assert len(rounds) == 1
        active_rr = rounds[0]
        assert active_rr.metrics_delta_json is not None
        assert active_rr.metrics_delta_json["kind"] == "holdout_4band"
        assert (t_store.project_dir / "review" / f"round_{active_rr.id}_candidates.parquet").is_file()
        bhash, bfiles, sfiles = tr_mod.discover_holdout_pair_files(con, t_store, mv, t_store.read_config())
        assert bhash
        assert bfiles
        assert sfiles
        assert tr_mod.discover_holdout_pair_files(con, t_store, None, t_store.read_config()) == ("", [], [])

        # Quarantine checks: holdout label_set and holdout_4band round_id must raise 409
        with pytest.raises(FuseProblemError) as e_ls:
            tr_mod.validate_training_params({"kind": "retrain_round", "label_set_id": "ls_ho"}, t_store)
        assert (e_ls.value.status_code, e_ls.value.code) == (409, "HOLDOUT_RETRAIN_FORBIDDEN")
        with pytest.raises(FuseProblemError) as e_rr:
            tr_mod.validate_training_params({"round_id": active_rr.id}, t_store)
        assert (e_rr.value.status_code, e_rr.value.code) == (409, "HOLDOUT_RETRAIN_FORBIDDEN")

    # Empty holdout pool raises 422 EMPTY_HOLDOUT_POOL
    con.execute(
        "CREATE TEMP TABLE empty_blk (unique_id_l VARCHAR, unique_id_r VARCHAR); CREATE TEMP TABLE empty_sc (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
    )
    with pytest.raises(FuseProblemError) as e_pool:
        tr_mod.persist_holdout_sample_round(
            con, t_store, label_set_id="ls_ho", model_version="v1", blocked_src="empty_blk", scored_src="empty_sc"
        )
    assert (e_pool.value.status_code, e_pool.value.code) == (422, "EMPTY_HOLDOUT_POOL")


def test_training_prior_stage_validation_tf_overrides_and_param_diff_edges(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify kind='prior' training, deterministic/training rule validation, TF override edges, sanitize_float, and parameter diff edges."""
    # Arrange
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_pr (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_pr VALUES (1,'Alice','Smith'),(2,'Alice','Smith'),(3,'Bob','Jones'),(4,'Bob','Brown');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "pr"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )

    # Act: prior-only training with deterministic rules, explicit threshold_weight=2.4 calibrated flag, tolerance/max_iterations
    _run_job(
        t_store,
        "j_prior_only",
        "train_prior",
        {
            "kind": "prior",
            "deterministic_matching_rules": "l.fn = r.fn AND l.sn = r.sn",
            "threshold_weight": 2.4,
            "max_iterations": 5,
            "tolerance": 1e-4,
            "materialize_tf_tables": False,
        },
    )
    with t_store.get_sqlite_session() as s:
        mv = s.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.kind == "prior"
        assert mv.settings_json.get("__fuse_threshold_calibrated") is True
        assert 1e-9 <= float(mv.settings_json["probability_two_random_records_match"]) <= 1.0 - 1e-9

    # Validation error branches
    for bad, pat in (
        ({"training_rule": 123}, "training_rule must be"),
        ({"deterministic_matching_rules": 123}, "deterministic_matching_rules must be"),
    ):
        with pytest.raises(ValueError, match=pat):
            tr_mod.validate_training_params(bad, t_store)
    assert tr_mod.sanitize_float("bad") == 0.0
    assert tr_mod.sanitize_float(float("nan")) == 0.0
    assert tr_mod.sanitize_float(float("inf")) == 0.0

    # TF overrides with full comparison_levels + non-mapping passthrough + _strip_unfixed_m_probs
    ov_cmps = tr_mod._apply_tf_column_overrides([_exact("sn"), "raw_entry"], ["sn"])
    assert any(lv.get("tf_adjustment") is True for lv in ov_cmps[0]["comparison_levels"])
    assert ov_cmps[1] == "raw_entry"
    fixed_c = _exact("sn")
    fixed_c["comparison_levels"][1]["m_probability"] = 0.9
    fixed_c["comparison_levels"][1]["fix_m_probability"] = True
    fixed_c["comparison_levels"][2]["m_probability"] = 0.1
    stripped = tr_mod._strip_unfixed_m_probs([fixed_c])
    assert stripped[0]["comparison_levels"][1]["m_probability"] == pytest.approx(0.9)
    assert "m_probability" not in stripped[0]["comparison_levels"][2]
    assert tr_mod._strip_unfixed_m_probs("not_a_list") == []

    # Parameter diff edge cases (None settings, null-only levels, non-positive probs, bool/nan)
    assert tr_mod.compute_model_parameter_diffs(None, None) == {}
    edge_l = {
        "probability_two_random_records_match": True,
        "comparisons": [
            "skip",
            {
                "output_column_name": "x",
                "comparison_levels": [
                    {"is_null_level": True},
                    {"sql_condition": "ELSE", "m_probability": 0.0, "u_probability": -1.0},
                ],
            },
        ],
    }
    edge_r = {
        "probability_two_random_records_match": float("nan"),
        "comparisons": [
            {
                "output_column_name": "x",
                "comparison_levels": [
                    {"is_null_level": True},
                    {"sql_condition": "ELSE", "m_probability": 0.5, "u_probability": 0.5},
                ],
            }
        ],
    }
    diff_edge = tr_mod.compute_model_parameter_diffs(edge_l, edge_r)
    assert len(diff_edge["comparisons"][0]["levels"]) == 1
    assert diff_edge["comparisons"][0]["levels"][0]["weight_left"] is None
    assert diff_edge["comparisons"][0]["levels"][0]["weight_right"] == pytest.approx(0.0)

    # Error branches: missing comparisons, missing rules, missing tables
    t_store.write_config({**t_store.read_config(), "comparisons": []})
    with pytest.raises(ValueError, match="Comparisons are required"):
        _run_job(t_store, "j_no_cmp", "train_em", {"kind": "em"})
    t_store.write_config({**t_store.read_config(), "comparisons": [_exact("sn")], "blocking": []})
    with pytest.raises(ValueError, match="rules_to_train is required"):
        _run_job(t_store, "j_no_rule", "train_em", {"kind": "em"})
    monkeypatch.setattr(su, "resolve_input_tables", lambda *_a, **_kw: {})
    with pytest.raises(ValueError, match="Input tables are required"):
        _run_job(t_store, "j_no_tbl", "train_em", {"kind": "em"})


def test_holdout_token_parsing_exact_matrix() -> None:
    """Verify exact boundaries of _fallback_colon_token, _match_source_prefixed_token, and _parse_round_pair_token."""
    assert tr_mod._fallback_colon_token(["a", "x", "y", "a", "z", "w"], "def") == ("a", "x:y", "a", "z:w")
    assert tr_mod._fallback_colon_token(["", "x", "a", "b", "c"], "def") is None
    assert tr_mod._fallback_colon_token(["a", "", "a", "z", "w"], "def") is None
    assert tr_mod._fallback_colon_token(["a", "x", "y", "a", ""], "def") is None
    assert tr_mod._fallback_colon_token(["a", "b", "c", "d", "e"], "def") is None
    assert tr_mod._fallback_colon_token(["s1", "u1", "s2", "u2"], "def") == ("s1", "u1", "s2", "u2")
    assert tr_mod._fallback_colon_token(["", "u1", "", "u2"], "def") == ("def", "u1", "def", "u2")
    assert tr_mod._fallback_colon_token(["s1", "", "s2", "u2"], "def") is None
    assert tr_mod._fallback_colon_token(["s1", "u1", "s2", ""], "def") is None
    assert tr_mod._fallback_colon_token(["u1", "u2"], "def") == ("def", "u1", "def", "u2")
    assert tr_mod._fallback_colon_token(["", "u2"], "def") is None
    assert tr_mod._fallback_colon_token(["u1", ""], "def") is None
    assert tr_mod._fallback_colon_token(["a", "b", "c"], "def") is None

    assert tr_mod._parse_round_pair_token("s1:::u1:::s2", "d0") is None
    assert tr_mod._parse_round_pair_token(":::u1::::::u2", "d0") == ("d0", "u1", "d0", "u2")
    assert tr_mod._parse_round_pair_token(":::u1:::s2:::u2", "d0") == ("d0", "u1", "s2", "u2")
    assert tr_mod._parse_round_pair_token("s1:::u1::::::u2", "d0") == ("s1", "u1", "d0", "u2")
    assert tr_mod._parse_round_pair_token("s1::::::s2:::u2", "d0") is None
    assert tr_mod._parse_round_pair_token("crm:id:1:erp:id:2", "d0", ["crm", "erp"]) == ("crm", "id:1", "erp", "id:2")
    assert tr_mod._parse_round_pair_token("CRM:u1:ERP:u2", "d0", ["crm", "erp"]) == ("CRM", "u1", "ERP", "u2")
    assert tr_mod._parse_round_pair_token("crm:only_one", "d0", ["crm"]) is None
    assert tr_mod._parse_round_pair_token("crm:a:b", "d0", ["crm"]) is None
    assert tr_mod._match_source_prefixed_token("crm::erp:u2", ["crm", "erp"]) is None


def test_holdout_uid_resolution_seen_pairs_and_missing_model(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _resolve_holdout_uid_and_source, _collect_non_holdout_seen_pairs mirroring, discover_holdout_pair_files, and missing-model 409."""
    from fused_engine.errors import FuseProblemError
    from fused_engine.storage.models import ReviewRound

    mv_uid = ModelVersion(version="v_uid", kind="em", settings_json={"unique_id_column_name": "mv_pk"})
    assert tr_mod._resolve_holdout_uid_and_source(
        {"sources": [{"name": "crm", "unique_id_col": "s_pk"}]}, {"crm": "src_crm"}, mv_uid
    ) == ("mv_pk", "crm")
    assert tr_mod._resolve_holdout_uid_and_source(
        {"unique_id_column_name": "cfg_pk", "sources": [{"name": " "}]}, {"crm": "src_crm"}, None
    ) == ("cfg_pk", "default")
    assert tr_mod._resolve_holdout_uid_and_source(
        {
            "sources": [{"name": "a", "unique_id_col": "pk"}, {"name": "b", "unique_id_col": "pk"}],
            "link_mode": "link_only",
        },
        {"a": "src_a", "b": "src_b"},
        None,
    ) == ("pk", "default")
    assert tr_mod._resolve_holdout_uid_and_source(
        {
            "sources": [{"name": "a", "unique_id_col": "pk1"}, {"name": "b", "unique_id_col": "pk2"}],
            "link_mode": "link_only",
        },
        {"a": "src_a", "b": "src_b"},
        None,
    ) == (None, "default")
    assert tr_mod._resolve_holdout_uid_and_source({}, {"solo": "src_solo"}, None) == (None, "solo")

    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", blocking_hash="initial", applied=True, settings_json={}),
                LabelSet(id="ls_h1", name="H", kind="human"),
                LabelSet(id="ls_ho1", name="HO", kind="holdout"),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    id="s1",
                    label_set_id="ls_h1",
                    uid_l="1",
                    src_l="default",
                    uid_r="2",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="s2",
                    label_set_id="ls_h1",
                    uid_l="3",
                    src_l="crm",
                    uid_r="4",
                    src_r="crm",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="s3",
                    label_set_id="ls_h1",
                    uid_l="5",
                    src_l="default",
                    uid_r="6",
                    src_r="crm",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="s4",
                    label_set_id="ls_ho1",
                    uid_l="9",
                    src_l="crm",
                    uid_r="10",
                    src_r="crm",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="holdout",
                ),
                ReviewRound(
                    id="rr_ab",
                    label_set_id="ls_h1",
                    model_in_version="v1",
                    status="aborted",
                    record_ids_json=["crm:::7:::crm:::8"],
                ),
            ]
        )
        s.commit()
    seen = tr_mod._collect_non_holdout_seen_pairs(t_store, "crm")
    assert {
        ("default", "1", "default", "2"),
        ("crm", "1", "crm", "2"),
        ("default", "3", "default", "4"),
        ("crm", "3", "crm", "4"),
        ("default", "5", "crm", "6"),
    } <= set(seen)
    assert {("crm", "5", "crm", "6"), ("crm", "9", "crm", "10"), ("crm", "7", "crm", "8")}.isdisjoint(seen)

    con = t_store.get_duckdb_connection()
    with t_store.get_sqlite_session() as s:
        mv_init = s.get(ModelVersion, "v1")
    assert tr_mod.discover_holdout_pair_files(con, t_store, mv_init, {"blocking": []}) == ("", [], [])
    monkeypatch.setattr(tr_mod, "run_training_job", lambda _ctx: None)
    monkeypatch.setattr(t_store, "get_active_or_latest_model", lambda *_a, **_kw: None)
    with pytest.raises(FuseProblemError) as exc_nm:
        _run_job(
            t_store, "j_ho_nomv", "holdout_benchmark", {"label_set_id": "ls_ho1"}, tr_mod.run_holdout_benchmark_job
        )
    assert (exc_nm.value.status_code, exc_nm.value.code) == (409, "MODEL_NOT_FOUND")


def test_clamping_em_sampling_comp_cols_and_tf_helpers_exact(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact boundaries of clamping, _resolve_em_proportion, _resolve_em_rule_max_pairs, _comp_cols, _extract_settings_tf_columns, and _apply_tf_column_overrides."""
    from types import SimpleNamespace

    # _clamp_settings_probabilities & _clamp_level_probs exact bounds
    raw_s: dict[str, Any] = {
        "probability_two_random_records_match": 0.0,
        "comparisons": [
            "skip_me",
            {
                "comparison_levels": [
                    {"is_null_level": True, "m_probability": 0.0, "u_probability": 1.0},
                    {"m_probability": 0.0, "u_probability": 1.0},
                    {"m_probability": 1.0, "u_probability": 0.0},
                    {"m_probability": None, "u_probability": 0.5},
                    {"m_probability": float("nan"), "u_probability": False},
                ]
            },
        ],
    }
    clamped = tr_mod._clamp_settings_probabilities(raw_s)
    assert clamped["probability_two_random_records_match"] == pytest.approx(1e-9, abs=0.0)
    assert tr_mod._clamp_settings_probabilities({"probability_two_random_records_match": 2.0})[
        "probability_two_random_records_match"
    ] == pytest.approx(1.0 - 1e-9, abs=0.0)
    assert (
        tr_mod._clamp_settings_probabilities({"probability_two_random_records_match": None})[
            "probability_two_random_records_match"
        ]
        is None
    )
    lvs = clamped["comparisons"][1]["comparison_levels"]
    assert (lvs[0]["m_probability"], lvs[0]["u_probability"]) == (0.0, 1.0)
    assert (lvs[1]["m_probability"], lvs[1]["u_probability"]) == (
        pytest.approx(1e-6, abs=0.0),
        pytest.approx(1.0 - 1e-6, abs=0.0),
    )
    assert (lvs[2]["m_probability"], lvs[2]["u_probability"]) == (
        pytest.approx(1.0 - 1e-6, abs=0.0),
        pytest.approx(1e-6, abs=0.0),
    )
    assert (lvs[3]["m_probability"], lvs[3]["u_probability"]) == (None, pytest.approx(0.5))
    assert "m_probability" not in lvs[4]
    assert "u_probability" not in lvs[4]

    # _resolve_em_proportion boundaries
    assert tr_mod._resolve_em_proportion(500_000, {}) == pytest.approx(1.0)
    assert tr_mod._resolve_em_proportion(500_001, {}) == pytest.approx(500_000.0 / 500_001.0)
    assert tr_mod._resolve_em_proportion(1_000_000, {"record_sample_proportion": 0.25}) == pytest.approx(0.25)
    assert tr_mod._resolve_em_proportion(100, {"record_sample_proportion": 0.05}) == pytest.approx(0.1)
    assert tr_mod._resolve_em_proportion(100, {"record_sample_proportion": 0.1}) == pytest.approx(0.1)
    assert tr_mod._resolve_em_proportion(0, {"record_sample_proportion": 0.5}) == pytest.approx(0.5)

    # _resolve_em_rule_max_pairs boundaries
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", 777, 0.5) == 777
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 1.0) is None
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 0.0) is None
    monkeypatch.setattr(splink_training, "probe_em_rule_pair_count", lambda *_a: None)
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 0.5) is None
    monkeypatch.setattr(splink_training, "probe_em_rule_pair_count", lambda *_a: 0.0)
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 0.5) is None
    monkeypatch.setattr(splink_training, "probe_em_rule_pair_count", lambda *_a: 1000.0)
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 0.5) == 250
    monkeypatch.setattr(splink_training, "probe_em_rule_pair_count", lambda *_a: 1.0)
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 0.1) == 1

    # _comp_cols & _ensure_em_comparison_coverage
    assert tr_mod._comp_cols(cl.ExactMatch("first_name")) == ["first_name"]
    assert tr_mod._comp_cols(SimpleNamespace(as_dict=lambda: {"output_column_name": "city"})) == ["city"]
    assert tr_mod._comp_cols(SimpleNamespace(col_name="zip_code")) == ["zip_code"]
    assert tr_mod._comp_cols(SimpleNamespace()) == []
    assert tr_mod._comp_cols(
        {"comparison_levels": [{"sql_condition": "ELSE"}, {"sql_condition": 'l."sn" = r."sn"'}]}
    ) == ["sn"]
    assert tr_mod._comp_cols({"comparison_levels": [{"sql_condition": '"my""col_l" = "my""col_r"'}]}) == ['my"col']
    assert tr_mod._ensure_em_comparison_coverage(["l.a = r.a"], [{"output_column_name": "a"}]) == ["l.a = r.a"]
    syn = tr_mod._ensure_em_comparison_coverage(
        ["l.a = r.a"], [{"output_column_name": "a"}, {"output_column_name": "b"}, {"output_column_name": "c"}]
    )
    assert 'l."b" = r."b" AND l."c" = r."c"' in syn

    # _extract_settings_tf_columns & _apply_tf_column_overrides & _materialize_tf_tables
    tf_s = {
        "comparisons": [
            "bad",
            {
                "output_column_name": "fn",
                "comparison_levels": [{"tf_adjustment_column": "fn_tf"}, {"tf_adjustment": True}],
            },
            {"column_name": "city", "term_frequency_adjustments": True},
        ]
    }
    assert tr_mod._extract_settings_tf_columns(tf_s) == ["fn_tf", "fn", "city"]
    ov = tr_mod._apply_tf_column_overrides([_exact("fn"), _exact("sn")], ["fn"])
    assert ov[0]["comparison_levels"][0].get("tf_adjustment") is None
    assert ov[0]["comparison_levels"][1]["tf_adjustment"] is True
    assert ov[0]["comparison_levels"][2].get("tf_adjustment") is None
    assert all("tf_adjustment" not in lv for lv in ov[1]["comparison_levels"])
    assert tr_mod._apply_tf_column_overrides([_exact("fn")], []) == [_exact("fn")]
    assert tr_mod._materialize_tf_tables(None, t_store, SimpleNamespace(_db_api=None), {}, {}, {}) == []


def test_parameter_diff_helpers_and_atomic_json_exact(tmp_path: Path) -> None:
    """Verify exact behavior of parameter diff helpers, _resolve_initial_threshold, and write_json_atomic."""
    assert tr_mod._finite_prob(0.1234567896, digits=6) == pytest.approx(0.123457)
    assert tr_mod._finite_prob(True) is None
    assert tr_mod._raw_bayes_weight(0.8, 0.2) == pytest.approx(2.0)
    assert tr_mod._raw_bayes_weight(0.0, 0.2) is None
    assert tr_mod._raw_bayes_weight(0.8, 0.0) is None
    assert tr_mod._bayes_weight(0.8, 0.2) == pytest.approx(2.0)
    assert tr_mod._bayes_weight(None, 0.2) is None
    assert tr_mod._level_key_and_label({"sql_condition": "  a =   b  ", "label_for_charts": "  Exact  "}, 2) == (
        "a = b",
        "Exact",
    )
    assert tr_mod._level_key_and_label({}, 2) == ("Level 3", "Level 3")
    same_lv = {"sql_condition": '"x_l" = "x_r"', "m_probability": 0.8, "u_probability": 0.2}
    d_same = tr_mod._diff_level_pair(same_lv, same_lv, "fb")
    assert d_same is not None
    assert (d_same["changed"], d_same["m_delta"], d_same["u_delta"], d_same["weight_delta"]) == (False, 0.0, 0.0, 0.0)
    d_null_val = tr_mod._diff_level_pair(
        {"is_null_level": True, "m_probability": 0.5, "u_probability": 0.5}, {"is_null_level": True}, "Null"
    )
    assert d_null_val is not None
    assert d_null_val["m_right"] is None
    assert d_null_val["m_delta"] is None
    assert tr_mod._diff_level_pair({"is_null_level": True}, {"is_null_level": True}, "Null") is None
    d_one = tr_mod.compute_model_parameter_diffs(None, {"probability_two_random_records_match": 0.05})
    assert d_one == {"probability_two_random_records_match": {"left": None, "right": 0.05, "delta": None}}

    assert tr_mod._resolve_initial_threshold({}, 0) == pytest.approx(2.4)
    assert tr_mod._resolve_initial_threshold({}, 5) == pytest.approx(0.0)
    assert tr_mod._resolve_initial_threshold({"threshold_weight": 1.2}, 0) == pytest.approx(1.2)
    jpath = tmp_path / "sub" / "out.json"
    tr_mod.write_json_atomic(jpath, {"a": 1}, indent=None)
    assert jpath.read_text(encoding="utf-8") == '{"a": 1}'


def test_prior_stage_prepare_inputs_and_u_only_training_exact(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _run_prior_stage kind='u' vs 'em', _prepare_training_linker_inputs clamping, and _capture_em_session_entry."""
    from types import SimpleNamespace

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_pu (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_pu VALUES (1,'Alice','Smith'),(2,'Alice','Smith'),(3,'Bob','Jones');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "pu"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
            "deterministic_matching_rules": ["l.fn = r.fn"],
        }
    )

    prior_calls: list[dict[str, Any]] = []

    def _spy_prior(**kw: Any) -> float:
        prior_calls.append(kw)
        return 0.02

    monkeypatch.setattr(splink_training, "estimate_probability_two_random_records_match", _spy_prior)
    _run_job(t_store, "j_u_only", "train_u", {"kind": "u", "max_pairs": 500, "applied": False})
    assert prior_calls == []
    with t_store.get_sqlite_session() as s:
        mv_u = s.get(ModelVersion, "v1")
        assert mv_u is not None
        assert (mv_u.kind, mv_u.applied) == ("u", False)

    _run_job(t_store, "j_em_pr", "train_em", {"kind": "em", "threshold_weight": 1.7})
    assert len(prior_calls) == 1
    assert prior_calls[0]["deterministic_matching_rules"] == ["l.fn = r.fn"]
    with t_store.get_sqlite_session() as s:
        mv_em = s.get(ModelVersion, "v2")
        assert mv_em is not None
        assert mv_em.threshold_weight == pytest.approx(1.7)
        assert mv_em.settings_json["probability_two_random_records_match"] == pytest.approx(0.02)
        assert "__fuse_threshold_calibrated" not in mv_em.settings_json

    s_lo, *_ = tr_mod._prepare_training_linker_inputs(
        con,
        t_store.read_config(),
        {"pu": "src_pu"},
        {"pu": "src_pu"},
        [],
        {"em_convergence": 1e-3, "max_iterations": 7},
        "em",
        "dedupe_only",
        "unique_id",
        0.0,
        {},
    )
    assert s_lo["probability_two_random_records_match"] == pytest.approx(1e-9, abs=0.0)
    assert (s_lo["max_iterations"], s_lo["em_convergence"]) == (7, pytest.approx(1e-3))
    s_hi, *_ = tr_mod._prepare_training_linker_inputs(
        con,
        t_store.read_config(),
        {"pu": "src_pu"},
        {"pu": "src_pu"},
        [],
        {},
        "em",
        "dedupe_only",
        "unique_id",
        2.0,
        {},
    )
    assert s_hi["probability_two_random_records_match"] == pytest.approx(1.0 - 1e-9, abs=0.0)
    assert tr_mod._capture_em_session_entry(None, 0, "r") is None
    assert tr_mod._capture_em_session_entry(SimpleNamespace(), 0, "r") is None
    entry_ok = tr_mod._capture_em_session_entry(
        SimpleNamespace(m_u_values_interactive_history_chart=lambda: {"mark": "bar"}), 1, "l.fn = r.fn"
    )
    assert entry_ok == {
        "session_index": 1,
        "blocking_rule": "l.fn = r.fn",
        "m_u_values_interactive_history_chart": {"mark": "bar"},
    }


def test_run_training_job_u_bounds_chunking_prior_tf_skip_and_progress(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_training_job u max_pairs/num_chunks bounds, prior TF skip, _run_prior_stage ckpt/recall, and _prepare_training_linker_inputs UID widen."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_trb (unique_id INT, alt_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_trb VALUES (1,10,'Alice','Smith'),(2,20,'Alice','Smith'),(3,30,'Bob','Jones');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "trb"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
            "deterministic_recall": 0.6,
        }
    )

    tf_calls: list[Any] = []
    u_calls: list[dict[str, Any]] = []
    em_calls: list[dict[str, Any]] = []

    def _spy_tf(*_a: Any, **_kw: Any) -> list[str]:
        tf_calls.append(1)
        return []

    monkeypatch.setattr(tr_mod, "_materialize_tf_tables", _spy_tf)
    monkeypatch.setattr(tr_mod, "estimate_u_using_random_sampling", lambda _lnk, **kw: u_calls.append(kw))
    monkeypatch.setattr(
        tr_mod, "estimate_parameters_using_expectation_maximisation", lambda _lnk, **kw: em_calls.append(kw)
    )
    monkeypatch.setattr(splink_training, "clamp_linker_probabilities", lambda _lnk: None)

    # kind='prior': skips TF, u_estimation, and em_training
    _run_job(t_store, "j_trb_pr", "train_prior", {"kind": "prior"})
    assert (tf_calls, u_calls, em_calls) == ([], [], [])

    # kind='u': clamps max_pairs to 50M, uses num_chunks=10 when total_rows > 500_000 else 1, skips EM
    monkeypatch.setattr(su, "count_table_rows", lambda *_a: 500_001)
    _run_job(t_store, "j_trb_u_big", "train_u", {"kind": "u", "max_pairs": 99_000_000})
    assert (len(tf_calls), len(em_calls)) == (1, 0)
    assert (u_calls[-1]["max_pairs"], u_calls[-1]["num_chunks"]) == (50_000_000, 10)

    # kind='em': ignores params['max_pairs'] for u_estimation (uses 5_000_000), uses num_chunks=1 at 500_000, reports exact progress steps
    monkeypatch.setattr(su, "count_table_rows", lambda *_a: 500_000)
    prog: list[tuple[int, int]] = []
    with t_store.get_sqlite_session() as s:
        s.add(Job(id="j_trb_em", kind="train_em", status="running", params_json={"kind": "em", "max_pairs": 1234}))
        s.commit()
    ctx = JobContext("j_trb_em", "train_em", {"kind": "em", "max_pairs": 1234}, t_store, threading.Event())
    monkeypatch.setattr(ctx, "report_progress", lambda a, b: prog.append((int(a), int(b))))
    tr_mod.run_training_job(ctx)
    assert (u_calls[-1]["max_pairs"], u_calls[-1]["num_chunks"]) == (5_000_000, 1)
    assert prog == [(10, 100), (30, 100), (60, 100), (85, 100), (95, 100), (100, 100)]

    # _prepare_training_linker_inputs widens when saved UID differs, skips when same case-insensitively
    from fused_engine.splink_layer.slt_scoring import prepare_widened_multisource_views as orig_widen

    widen_calls: list[str] = []

    def _spy_widen(*args: Any, **kw: Any) -> dict[str, str]:
        widen_calls.append(str(kw.get("uid_col")))
        return orig_widen(*args, **kw)

    monkeypatch.setattr(tr_mod, "prepare_widened_multisource_views", _spy_widen)
    tr_mod._prepare_training_linker_inputs(
        con,
        t_store.read_config(),
        {"trb": "src_trb"},
        {"trb": "src_trb"},
        [],
        {},
        "em",
        "dedupe_only",
        "unique_id",
        None,
        {"settings_dict": {"unique_id_column_name": "UNIQUE_ID", "comparisons": [_exact("fn")]}},
    )
    assert widen_calls == []
    tr_mod._prepare_training_linker_inputs(
        con,
        t_store.read_config(),
        {"trb": "src_trb"},
        {"trb": "src_trb"},
        [],
        {},
        "em",
        "dedupe_only",
        "unique_id",
        None,
        {"settings_dict": {"unique_id_column_name": "alt_id", "comparisons": [_exact("fn")]}},
    )
    assert widen_calls == ["alt_id"]

    # _run_prior_stage ckpt written only when det_rules or kind='prior' + recall precedence + write_json_atomic default indent
    ckpt_no = tmp_path / "no_pr.json"
    with t_store.get_sqlite_session() as s:
        s.add(Job(id="j_pr_no", kind="train_em", status="running", params_json={}))
        s.commit()
    tr_mod._run_prior_stage(
        JobContext("j_pr_no", "train_em", {}, t_store, threading.Event()),
        con,
        {"trb": "src_trb"},
        {"deterministic_recall": 0.6},
        {},
        "em",
        "dedupe_only",
        "unique_id",
        42,
        {},
        ckpt_no,
    )
    assert not ckpt_no.exists()
    jdef = tmp_path / "ind.json"
    tr_mod.write_json_atomic(jdef, {"k": "café"})
    jdef_txt = jdef.read_text(encoding="utf-8")
    assert "\n" in jdef_txt
    assert "café" in jdef_txt


def test_em_prop_max_pairs_tf_override_comp_cols_and_diff_precision(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact precision/boundaries for _resolve_em_proportion, _resolve_em_rule_max_pairs, _apply_tf_column_overrides, _comp_cols, _diff_level_pair, and save_model_version."""
    # _resolve_em_proportion & _resolve_em_rule_max_pairs precision boundaries
    assert tr_mod._resolve_em_proportion(100, {"record_sample_proportion": 0.09}) == pytest.approx(0.1)
    assert tr_mod._resolve_em_proportion(50, {"record_sample_proportion": 0.5}) == pytest.approx(0.5)
    assert tr_mod._resolve_em_proportion(5, {}) == pytest.approx(1.0)
    monkeypatch.setattr(splink_training, "probe_em_rule_pair_count", lambda *_a: 160.0)
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 0.25) == 10
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 1.5) is None
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, -0.5) is None
    monkeypatch.setattr(splink_training, "probe_em_rule_pair_count", lambda *_a: -5.0)
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 0.25) is None

    # _apply_tf_column_overrides: non-mapping before target, break after first non-null non-ELSE level, col_name & column fallbacks
    two_lvl = {
        "col_name": "fn",
        "comparison_levels": [
            {"is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"'},
            {"sql_condition": 'lev("fn_l", "fn_r") <= 1'},
            {"sql_condition": "ELSE"},
        ],
    }
    ov2 = tr_mod._apply_tf_column_overrides(["skip", two_lvl, {"column": "city"}], ["fn", "city"])
    assert ov2[1]["comparison_levels"][1]["tf_adjustment"] is True
    assert "tf_adjustment" not in ov2[1]["comparison_levels"][2]
    assert ov2[2]["term_frequency_adjustments"] is True

    # _comp_cols key precedence & _ensure_em_comparison_coverage quoted-col + >=2 others
    assert tr_mod._comp_cols({"column_name": "c1", "col_name": "c2"}) == ["c1"]
    assert tr_mod._comp_cols({"col_name": "c2", "column": "c3"}) == ["c2"]
    assert tr_mod._comp_cols({"column": "c3", "output_column_name": "c4"}) == ["c3"]
    assert (
        tr_mod._ensure_em_comparison_coverage(
            ["l.a = r.a"],
            [
                {"output_column_name": "a"},
                {"output_column_name": "b"},
                {"output_column_name": "c"},
                {"output_column_name": "d"},
            ],
        )[-1]
        == 'l."b" = r."b" AND l."c" = r."c"'
    )
    assert (
        tr_mod._ensure_em_comparison_coverage(
            ['l."x""y" = r."x""y"'],
            [{"output_column_name": 'x"y'}, {"output_column_name": "b"}, {"output_column_name": "c"}],
        )[-1]
        == 'l."b" = r."b" AND l."c" = r."c"'
    )

    # _diff_level_pair & compute_model_parameter_diffs 9-digit rounding + all changed directions
    l_lv = {
        "label_for_charts": "L",
        "sql_condition": '"a_l"="a_r"',
        "m_probability": 0.1234567894,
        "u_probability": 0.2345678916,
    }
    r_lv = {"m_probability": 0.2234567896, "u_probability": 0.1345678914}
    d_lr = tr_mod._diff_level_pair(l_lv, r_lv, "FB")
    assert d_lr is not None
    assert (d_lr["label"], d_lr["sql_condition"], d_lr["changed"]) == ("L", '"a_l"="a_r"', True)
    assert (d_lr["m_left"], d_lr["m_right"], d_lr["m_delta"]) == (0.123456789, 0.22345679, 0.1)
    assert (d_lr["u_left"], d_lr["u_right"], d_lr["u_delta"]) == (0.234567892, 0.134567891, -0.1)
    d_only_l = tr_mod._diff_level_pair(l_lv, {}, "FB")
    d_only_r = tr_mod._diff_level_pair({}, r_lv, "FB")
    assert d_only_l is not None
    assert d_only_l["changed"] is True
    assert d_only_r is not None
    assert (d_only_r["changed"], d_only_r["label"], d_only_r["sql_condition"]) == (True, "FB", "")
    d_m_down = tr_mod._diff_level_pair(
        {"m_probability": 0.8, "u_probability": 0.2}, {"m_probability": 0.7, "u_probability": 0.2}, "FB"
    )
    d_u_up = tr_mod._diff_level_pair(
        {"m_probability": 0.8, "u_probability": 0.2}, {"m_probability": 0.8, "u_probability": 0.3}, "FB"
    )
    assert d_m_down is not None
    assert d_m_down["changed"] is True
    assert d_u_up is not None
    assert d_u_up["changed"] is True
    pdiff = tr_mod.compute_model_parameter_diffs(
        {"probability_two_random_records_match": 0.1234567894}, {"probability_two_random_records_match": 0.2234567896}
    )
    assert pdiff["probability_two_random_records_match"] == {"left": 0.123456789, "right": 0.22345679, "delta": 0.1}

    # save_model_version calibrated flag boundaries (label_count=1 vs 0, exact 1e-9 tolerance)
    with t_store.get_sqlite_session() as s:
        mv_lc1 = tr_mod.save_model_version(s, t_store, {}, {"threshold_weight": 2.4, "label_count": 1})
        mv_lc0 = tr_mod.save_model_version(s, t_store, {}, {"threshold_weight": 2.4 + 5e-10, "label_count": 0})
        mv_out = tr_mod.save_model_version(s, t_store, {}, {"threshold_weight": 2.4 + 2e-9, "label_count": 0})
        assert "__fuse_threshold_calibrated" not in mv_lc1.settings_json
        assert mv_lc0.settings_json.get("__fuse_threshold_calibrated") is True
        assert "__fuse_threshold_calibrated" not in mv_out.settings_json


def test_resolve_em_rule_max_pairs_probe_fallback_and_tf_em_default(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _resolve_em_rule_max_pairs avoids probing 1.0 when >0, falls back on 0.0, and _run_em_sessions defaults estimate_without_term_frequencies from linker TF columns."""
    from types import SimpleNamespace

    probe_props: list[float] = []

    def _probe_nonzero(_lnk: Any, _rule: str, prop: float) -> float:
        probe_props.append(prop)
        return 50.0 if prop < 1.0 else 999.0

    monkeypatch.setattr(splink_training, "probe_em_rule_pair_count", _probe_nonzero)
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 0.2) == 2
    assert probe_props == [pytest.approx(0.2)]

    probe_props.clear()

    def _probe_zero_then_full(_lnk: Any, _rule: str, prop: float) -> float:
        probe_props.append(prop)
        return 0.0 if prop < 1.0 else 100.0

    monkeypatch.setattr(splink_training, "probe_em_rule_pair_count", _probe_zero_then_full)
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 0.2) == 4
    assert probe_props == [pytest.approx(0.2), pytest.approx(1.0)]

    seen_no_tf: list[bool] = []

    def _fake_em(_lnk: Any, **kw: Any) -> tuple[None, Any]:
        seen_no_tf.append(bool(kw["estimate_without_term_frequencies"]))
        return (None, _lnk)

    monkeypatch.setattr(splink_training, "clamp_linker_probabilities", lambda lnk: lnk)
    monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _fake_em)
    lnk_tf = SimpleNamespace(_settings_obj=SimpleNamespace(_term_frequency_columns=[SimpleNamespace(name="fn")]))
    lnk_no_tf = SimpleNamespace(_settings_obj=SimpleNamespace(_term_frequency_columns=[]))
    ctx = JobContext("j_em_tf_def", "train_em", {}, t_store, threading.Event())
    tr_mod._run_em_sessions(ctx, lnk_tf, ["l.fn = r.fn"], 1, 100, {})
    tr_mod._run_em_sessions(ctx, lnk_no_tf, ["l.fn = r.fn"], 1, 100, {})
    assert seen_no_tf == [False, True]


def test_holdout_benchmark_defaults_seen_pair_mirroring_and_token_edges(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_holdout_benchmark_job default cutpoints/n_per_band/score_floor, persist_holdout_sample_round defaults, and _collect_non_holdout_seen_pairs ordering."""
    from fused_engine.storage.models import ReviewRound

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_hm (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_hm VALUES ('1','A'),('2','A');")
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "hm"}],
            "blocking": ["l.fn = r.fn"],
            "comparisons": [_exact("fn")],
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="bh_hm",
                    applied=True,
                    settings_json={"comparisons": [_exact("fn")]},
                ),
                LabelSet(id="ls_ho_m", name="HO", kind="holdout"),
                LabelSet(id="ls_hu_m", name="HU", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(id="rr_hu_ip", label_set_id="ls_hu_m", model_in_version="v1", status="in_progress"),
                ReviewRound(id="rr_ho_done", label_set_id="ls_ho_m", model_in_version="v1", status="completed"),
            ]
        )
        s.add_all(
            [
                Label(
                    id="m1",
                    label_set_id="ls_hu_m",
                    uid_l="1",
                    src_l="default",
                    uid_r="2",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="m2",
                    label_set_id="ls_hu_m",
                    uid_l="3",
                    src_l="zzz",
                    uid_r="4",
                    src_r="zzz",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

    # Mirroring for default_src > "default" ("zzz") and default_src == "default"
    seen_z = set(tr_mod._collect_non_holdout_seen_pairs(t_store, "zzz"))
    assert {
        ("default", "1", "default", "2"),
        ("zzz", "1", "zzz", "2"),
        ("zzz", "3", "zzz", "4"),
        ("default", "3", "default", "4"),
    } <= seen_z
    seen_d = set(tr_mod._collect_non_holdout_seen_pairs(t_store, "default"))
    assert {("default", "1", "default", "2"), ("zzz", "3", "zzz", "4")} <= seen_d

    # _fallback_colon_token & _parse_round_pair_token remaining boundaries (len==5, len==1, >4 ::: segments)
    assert tr_mod._fallback_colon_token(["a", "b", "a", "c", "d"], "def") == ("a", "b", "a", "c:d")
    assert tr_mod._fallback_colon_token(["solo"], "def") is None
    assert tr_mod._parse_round_pair_token("s1:::u1:::s2:::u2:::extra", "d0") == ("s1", "u1", "s2", "u2:::extra")
    assert tr_mod._parse_round_pair_token("src_crm:u1:crm:u2", "d0", ["crm", "src_crm"]) == (
        "src_crm",
        "u1",
        "crm",
        "u2",
    )

    # Spy on run_predict_job & persist_holdout_sample_round inside run_holdout_benchmark_job
    pred_params: list[dict[str, Any]] = []
    persist_kw: list[dict[str, Any]] = []
    monkeypatch.setattr(tr_mod, "run_predict_job", lambda c: pred_params.append(dict(c.params)))
    monkeypatch.setattr(tr_mod, "persist_holdout_sample_round", lambda _c, _s, **kw: persist_kw.append(kw))
    monkeypatch.setattr(tr_mod, "discover_holdout_pair_files", lambda *_a: ("bh_hm", [tmp_path / "b.parquet"], []))
    _run_job(t_store, "j_ho_def", "holdout_benchmark", {"label_set_id": "ls_ho_m"}, tr_mod.run_holdout_benchmark_job)
    assert pred_params[-1]["score_floor"] == pytest.approx(-4.0)
    assert (persist_kw[-1]["cutpoints"], persist_kw[-1]["n_per_band"]) == ([-4.0, 0.0, 4.0], 250)
    _run_job(
        t_store,
        "j_ho_c6",
        "holdout_benchmark",
        {"label_set_id": "ls_ho_m", "cutpoints": [-6.0, 0.0, 4.0], "n_per_band": 10},
        tr_mod.run_holdout_benchmark_job,
    )
    assert pred_params[-1]["score_floor"] == pytest.approx(-6.0)
    # When both bfiles and sfiles exist, run_predict_job is skipped
    monkeypatch.setattr(
        tr_mod, "discover_holdout_pair_files", lambda *_a: ("bh_hm", [tmp_path / "b.parquet"], [tmp_path / "s.parquet"])
    )
    n_before = len(pred_params)
    _run_job(t_store, "j_ho_skip", "holdout_benchmark", {"label_set_id": "ls_ho_m"}, tr_mod.run_holdout_benchmark_job)
    assert len(pred_params) == n_before


def test_p4_em_prop_and_comp_cols_exact() -> None:
    """Kill boundary mutants in _resolve_em_proportion and _comp_cols."""
    assert tr_mod._resolve_em_proportion(500_000, {}) == pytest.approx(1.0)
    assert tr_mod._resolve_em_proportion(1_000_000, {}) == pytest.approx(0.5)
    assert tr_mod._resolve_em_proportion(11, {"record_sample_proportion": 0.95}) == pytest.approx(0.95)
    assert tr_mod._resolve_em_proportion(100, {"record_sample_proportion": 0.05}) == pytest.approx(0.1)
    assert tr_mod._resolve_em_proportion(100, {"record_sample_proportion": 1.0}) == pytest.approx(1.0)
    assert tr_mod._resolve_em_proportion(0, {"record_sample_proportion": 0.5}) == pytest.approx(0.5)
    assert tr_mod._resolve_em_proportion(-1, {"record_sample_proportion": 0.5}) == pytest.approx(0.5)
    assert tr_mod._comp_cols(
        {
            "comparison_levels": [
                {"sql_condition": '"a""b_l" = "a""b_r"'},
                {"sql_condition": "fn_l = fn_r"},
                {"sql_condition": "ELSE"},
                {"sql_condition": ""},
            ]
        }
    ) == ['a"b', "fn"]
    assert tr_mod._comp_cols(
        {
            "comparison_levels": [
                {"sql_condition": 'INVALID ((("q""c_l" === ??'},
                {"sql_condition": "INVALID (((raw_l === ??"},
            ]
        }
    ) == ['q"c', "raw"]
    tf_hi = tr_mod._apply_tf_column_overrides(
        [{"col_name": "zzz", "comparison_levels": [{"sql_condition": "else"}, {"sql_condition": "zzz_l = zzz_r"}]}],
        ["zzz"],
    )
    assert "tf_adjustment" not in tf_hi[0]["comparison_levels"][0]
    assert tf_hi[0]["comparison_levels"][1]["tf_adjustment"] is True


def test_p4_training_u_bounds_prior_and_artifacts(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill boundary mutants in run_training_job, _run_em_sessions, _run_prior_stage, write_json_atomic, _commit_applied, and _write_model_artifacts."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_p4 (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_p4 VALUES (1,'Ada','Lovelace'),(2,'Ada','Lovelace'),(3,'Bob','Lee');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "p4"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )

    tf_calls: list[int] = []
    u_calls: list[dict[str, Any]] = []
    em_calls: list[dict[str, Any]] = []

    def _spy_tf(*_a: Any, **_kw: Any) -> list[str]:
        tf_calls.append(1)
        return []

    monkeypatch.setattr(tr_mod, "_materialize_tf_tables", _spy_tf)
    monkeypatch.setattr(tr_mod, "estimate_u_using_random_sampling", lambda _lnk, **kw: u_calls.append(kw))
    monkeypatch.setattr(
        tr_mod, "estimate_parameters_using_expectation_maximisation", lambda _lnk, **kw: em_calls.append(kw)
    )
    monkeypatch.setattr(splink_training, "clamp_linker_probabilities", lambda _lnk: None)

    _run_job(t_store, "j_p4_neg", "train_u", {"kind": "u", "max_pairs": 1})
    assert (u_calls[-1]["max_pairs"], u_calls[-1]["num_chunks"]) == (1, 1)
    _run_job(t_store, "j_p4_def", "train_u", {"kind": "u", "num_chunks": 4})
    assert (u_calls[-1]["max_pairs"], u_calls[-1]["num_chunks"]) == (5_000_000, 4)
    monkeypatch.setattr(su, "count_table_rows", lambda *_a: 500_001)
    _run_job(t_store, "j_p4_em1", "train_em", {"kind": "em"})
    assert len(tf_calls) == 3
    assert em_calls[-1]["max_pairs"] == 1_000_000
    monkeypatch.setattr(su, "count_table_rows", lambda *_a: 500_000)
    _run_job(t_store, "j_p4_em2", "train_em", {"kind": "em"})
    assert em_calls[-1]["max_pairs"] is None

    # _run_prior_stage writes ckpt when kind='prior' even with empty det_rules + write_json_atomic indent=2
    ckpt_pr = tmp_path / "pr_only.json"
    monkeypatch.setattr(splink_training, "estimate_probability_two_random_records_match", lambda **_kw: 0.03)
    with t_store.get_sqlite_session() as s:
        s.add(Job(id="j_p4_pr", kind="train_prior", status="running", params_json={}))
        s.commit()
    tr_mod._run_prior_stage(
        JobContext("j_p4_pr", "train_prior", {}, t_store, threading.Event()),
        con,
        {"p4": "src_p4"},
        {},
        {},
        "prior",
        "dedupe_only",
        "unique_id",
        42,
        {},
        ckpt_pr,
    )
    assert ckpt_pr.exists()
    assert ckpt_pr.read_text(encoding="utf-8") == '{"prior_prob": 0.03}'
    tr_mod.write_json_atomic(tmp_path / "ind2.json", {"x": 1})
    assert '\n  "x": 1\n' in (tmp_path / "ind2.json").read_text(encoding="utf-8")

    # _commit_applied with 3 models activating middle one + _write_model_artifacts skips missing dir
    with t_store.get_sqlite_session() as s:
        m1, m2, m3 = s.get(ModelVersion, "v1"), s.get(ModelVersion, "v2"), s.get(ModelVersion, "v3")
        assert m1 is not None
        assert m2 is not None
        assert m3 is not None
        tr_mod._activate_target(s, t_store, m2)
        s.refresh(m1)
        s.refresh(m2)
        s.refresh(m3)
        assert (m1.applied, m2.applied, m3.applied) == (False, True, False)
    missing_dir = tmp_path / "does_not_exist"
    tr_mod._write_model_artifacts(type("S", (), {"project_dir": missing_dir, "in_memory": False})(), m2, {}, "5.0.0")
    assert not missing_dir.exists()


def test_p4_param_diffs_and_holdout_uid_token_exact() -> None:
    """Kill boundary mutants in _diff_level_pair, compute_model_parameter_diffs, _resolve_holdout_uid_and_source, and _fallback_colon_token."""
    d_eq = tr_mod._diff_level_pair(
        {"sql_condition": '"x_l" = "x_r"', "m_probability": float("0.8123456"), "u_probability": float("0.2123456")},
        {"sql_condition": '"x_l" = "x_r"', "m_probability": float("0.8123456"), "u_probability": float("0.2123456")},
        "fb",
    )
    assert d_eq is not None
    assert d_eq["changed"] is False
    d_m_up = tr_mod._diff_level_pair(
        {"m_probability": 0.7, "u_probability": 0.2}, {"m_probability": 0.8, "u_probability": 0.2}, "fb"
    )
    d_u_dn = tr_mod._diff_level_pair(
        {"m_probability": 0.8, "u_probability": 0.3}, {"m_probability": 0.8, "u_probability": 0.2}, "fb"
    )
    d_null_u = tr_mod._diff_level_pair({"is_null_level": True}, {"is_null_level": True, "u_probability": 0.4}, "Null")
    assert d_m_up is not None
    assert d_m_up["changed"] is True
    assert d_u_dn is not None
    assert d_u_dn["changed"] is True
    assert d_null_u is not None
    assert d_null_u["u_right"] == pytest.approx(0.4)
    cdiff = tr_mod.compute_model_parameter_diffs(
        {
            "comparisons": [
                {
                    "column_name": "c1",
                    "comparison_levels": [{"sql_condition": "a=b", "m_probability": 0.8, "u_probability": 0.1}],
                },
                {
                    "col_name": "c2",
                    "comparison_levels": [{"sql_condition": "x=y", "m_probability": 0.5, "u_probability": 0.2}],
                },
            ]
        },
        {
            "comparisons": [
                {
                    "column": "c1",
                    "comparison_levels": [{"sql_condition": "a=b", "m_probability": 0.9, "u_probability": 0.1}],
                },
                {
                    "column": "c2",
                    "comparison_levels": [{"sql_condition": "x=y", "m_probability": 0.5, "u_probability": 0.2}],
                },
            ]
        },
    )
    assert [c["column"] for c in cdiff["comparisons"]] == ["c1", "c2"]

    assert tr_mod._resolve_holdout_uid_and_source(
        {"sources": [{"name": "s1", "unique_id_col": "u1"}], "link_mode": "dedupe_only"}, {}, None
    ) == ("u1", "s1")
    assert tr_mod._resolve_holdout_uid_and_source(
        {
            "sources": [{"name": "s1", "unique_id_col": "u1"}, {"name": "s2", "unique_id_col": "u2"}],
            "link_mode": "link_only",
        },
        {},
        None,
    ) == (None, "default")
    assert tr_mod._resolve_holdout_uid_and_source({"sources": [], "link_mode": "link_and_dedupe"}, {}, None) == (
        None,
        "default",
    )
    assert tr_mod._fallback_colon_token(["", "b", "", "c", "d"], "def") is None
    assert tr_mod._fallback_colon_token(["a", "b", "c", "a", "d"], "def") == ("a", "b:c", "a", "d")
    assert tr_mod._fallback_colon_token(["a", "b", "c", "d"], "def") == ("a", "b", "c", "d")
    assert tr_mod._fallback_colon_token(["a", "b", "c", "a"], "def") == ("a", "b", "c", "a")


def test_p4_holdout_persist_and_seen_pairs_exact(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill boundary mutants in _collect_non_holdout_seen_pairs, persist_holdout_sample_round, and run_holdout_benchmark_job."""
    from fused_engine.storage.models import ReviewRound

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_p4h (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_p4h VALUES ('1','A'),('2','A');")
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "p4h"}],
            "blocking": ["l.fn = r.fn"],
            "comparisons": [_exact("fn")],
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="bh_p4h",
                    applied=True,
                    settings_json={"comparisons": [_exact("fn")]},
                ),
                LabelSet(id="ls_ho_p4", name="HO", kind="holdout"),
                LabelSet(id="ls_hu_p4", name="HU", kind="human"),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_hu_act",
                    label_set_id="ls_hu_p4",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["default:::10:::default:::20"],
                ),
                ReviewRound(
                    id="rr_hu_ab",
                    label_set_id="ls_hu_p4",
                    model_in_version="v1",
                    status="aborted",
                    record_ids_json=["default:::90:::default:::91"],
                ),
                ReviewRound(id="rr_ho_stale", label_set_id="ls_ho_p4", model_in_version="v1", status="in_progress"),
                ReviewRound(id="rr_ho_done", label_set_id="ls_ho_p4", model_in_version="v1", status="completed"),
            ]
        )
        s.add_all(
            [
                Label(
                    id="p4l1",
                    label_set_id="ls_hu_p4",
                    uid_l="1",
                    src_l="default",
                    uid_r="2",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="p4l2",
                    label_set_id="ls_hu_p4",
                    uid_l="3",
                    src_l="mmm",
                    uid_r="4",
                    src_r="mmm",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="p4l3",
                    label_set_id="ls_hu_p4",
                    uid_l="5",
                    src_l="aaa",
                    uid_r="6",
                    src_r="default",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="p4l4",
                    label_set_id="ls_hu_p4",
                    uid_l="7",
                    src_l="default",
                    uid_r="8",
                    src_r="zzz",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="p4l5",
                    label_set_id="ls_hu_p4",
                    uid_l="9",
                    src_l="aaa",
                    uid_r="10",
                    src_r="mmm",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="p4l6",
                    label_set_id="ls_hu_p4",
                    uid_l="11",
                    src_l="mmm",
                    uid_r="12",
                    src_r="zzz",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="p4l7",
                    label_set_id="ls_hu_p4",
                    uid_l="13",
                    src_l="zzz",
                    uid_r="14",
                    src_r="mmm",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
                Label(
                    id="p4l8",
                    label_set_id="ls_hu_p4",
                    uid_l="15",
                    src_l="mmm",
                    uid_r="16",
                    src_r="aaa",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

    assert set(tr_mod._collect_non_holdout_seen_pairs(t_store, "mmm")) == {
        ("default", "1", "default", "2"),
        ("mmm", "1", "mmm", "2"),
        ("mmm", "3", "mmm", "4"),
        ("default", "3", "default", "4"),
        ("aaa", "5", "default", "6"),
        ("default", "7", "zzz", "8"),
        ("aaa", "9", "mmm", "10"),
        ("mmm", "11", "zzz", "12"),
        ("zzz", "13", "mmm", "14"),
        ("mmm", "15", "aaa", "16"),
        ("default", "10", "default", "20"),
        ("mmm", "10", "mmm", "20"),
    }

    sample_kw: list[dict[str, Any]] = []
    disc_calls: list[int] = []

    def _spy_sample(_c: Any, _b: Any, _s: Any, **kw: Any) -> dict[str, Any]:
        sample_kw.append(kw)
        return {
            "record_ids": ["p4h:::1:::p4h:::2"],
            "pairs": [],
            "cutpoints": list(kw["cutpoints"]),
            "N_h": {},
            "n_sampled": {},
            "pair_band": {},
        }

    def _spy_disc(*_a: Any) -> tuple[str, list[Path], list[Path]]:
        disc_calls.append(1)
        return ("bh_disc", [tmp_path / "b.parquet"], [])

    monkeypatch.setattr(tr_mod, "sample_holdout_bands", _spy_sample)
    monkeypatch.setattr(tr_mod, "discover_holdout_pair_files", _spy_disc)
    monkeypatch.setattr(tr_mod, "materialize_holdout_candidates", lambda *_a, **_kw: None)
    rr_new, _ = tr_mod.persist_holdout_sample_round(
        con, t_store, label_set_id="ls_ho_p4", model_version="v1", blocked_src="b", scored_src="s"
    )
    assert (list(sample_kw[-1]["cutpoints"]), sample_kw[-1]["n_per_band"], sample_kw[-1]["seed"]) == (
        [-4.0, 0.0, 4.0],
        250,
        42,
    )
    assert rr_new.metrics_delta_json is not None
    assert (len(disc_calls), rr_new.metrics_delta_json["blocking_hash"]) == (1, "bh_disc")
    with t_store.get_sqlite_session() as s:
        r_stale = s.get(ReviewRound, "rr_ho_stale")
        r_done = s.get(ReviewRound, "rr_ho_done")
        r_hu = s.get(ReviewRound, "rr_hu_act")
        assert (r_stale and r_stale.status, r_done and r_done.status, r_hu and r_hu.status) == (
            "aborted",
            "completed",
            "in_progress",
        )

    pred_p: list[dict[str, Any]] = []
    prog: list[tuple[int, int]] = []
    monkeypatch.setattr(tr_mod, "run_predict_job", lambda c: pred_p.append(dict(c.params)))
    with t_store.get_sqlite_session() as s:
        s.add(
            Job(
                id="j_ho_pos",
                kind="holdout_benchmark",
                status="running",
                params_json={"label_set_id": "ls_ho_p4", "cutpoints": [1.0, 2.0, 3.0]},
            )
        )
        s.commit()
    ctx_ho = JobContext(
        "j_ho_pos",
        "holdout_benchmark",
        {"label_set_id": "ls_ho_p4", "cutpoints": [1.0, 2.0, 3.0]},
        t_store,
        threading.Event(),
    )
    monkeypatch.setattr(ctx_ho, "report_progress", lambda a, b: prog.append((int(a), int(b))))
    tr_mod.run_holdout_benchmark_job(ctx_ho)
    assert pred_p[-1]["score_floor"] == pytest.approx(-4.0)
    assert (100, 100) in prog


def test_p6_training_misc_guards_em_sessions_tf_and_prior_exact(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill final surviving mutants in save_model_version, _insert_model_version, _write_model_artifacts, _done, _cleanup_linker_cursor, _finish_job, _resolve_rules, _run_em_sessions, _collect_tf_columns, _materialize_tf_tables, and _run_prior_stage."""
    from types import SimpleNamespace

    with t_store.get_sqlite_session() as s:
        mv_mod = tr_mod.save_model_version(s, t_store, {}, {"threshold_weight": 4.8, "label_count": 0})
        mv_neg = tr_mod.save_model_version(s, t_store, {}, {"threshold_weight": 2.4, "label_count": -1})
        assert "__fuse_threshold_calibrated" not in mv_mod.settings_json
        assert "__fuse_threshold_calibrated" not in mv_neg.settings_json
        assert mv_mod.seed == 42

    art_dir = tmp_path / "art_ok"
    art_dir.mkdir()
    tr_mod._write_model_artifacts(cast("Any", SimpleNamespace(project_dir=art_dir)), mv_mod, {"k": 1}, "5.0.0")
    assert (art_dir / "models" / mv_mod.version / "settings.json").is_file()
    tr_mod._write_model_artifacts(cast("Any", SimpleNamespace(project_dir=None)), mv_mod, {"k": 1}, "5.0.0")

    ck_calls: list[dict[str, Any]] = []
    ctx_d = JobContext("j_p6_d", "train_em", {}, t_store, threading.Event())
    monkeypatch.setattr(ctx_d, "record_checkpoint", lambda **kw: ck_calls.append(kw))
    tr_mod._done(ctx_d, "s1")
    assert (ck_calls[-1]["row_count"], ck_calls[-1]["duration_ms"]) == (0, 0)

    baks: list[int] = []
    stages: list[bool] = []
    monkeypatch.setattr(t_store, "backup_sqlite", lambda: baks.append(1))
    monkeypatch.setattr(
        t_store, "mark_stage_done", lambda _s, **kw: stages.append(bool(kw.get("invalidate_downstream")))
    )
    tr_mod._finish_job(ctx_d, t_store)
    assert (baks, stages) == ([], [True])

    dropped: list[Any] = []
    monkeypatch.setattr(tr_mod, "drop_created_tables", lambda _c, lnk: dropped.append(lnk))
    dummy_con = SimpleNamespace(close=lambda: None)
    tr_mod._cleanup_linker_cursor(dummy_con, None)
    assert dropped == []
    fake_lnk = SimpleNamespace(_db_api=object())
    tr_mod._cleanup_linker_cursor(dummy_con, fake_lnk)
    assert dropped == [fake_lnk]

    assert tr_mod._ensure_em_comparison_coverage(["l.a = r.a"], [{"output_column_name": "a"}], ["l.b = r.b"]) == [
        "l.a = r.a"
    ]
    assert tr_mod._ensure_em_comparison_coverage([], [{"output_column_name": "a"}, {"output_column_name": "b"}]) == []
    assert tr_mod._collect_tf_columns(
        SimpleNamespace(), {}, {"tf_adjustment_columns": ["bad col!", "valid_col", "VALID_COL", ""]}
    ) == ["valid_col"]
    tf_mat: list[int] = []
    monkeypatch.setattr(tr_mod, "materialize_tf_tables", lambda *_a, **_kw: tf_mat.append(1))
    assert (
        tr_mod._materialize_tf_tables(
            None, t_store, fake_lnk, {"a": "t"}, {"comparisons": []}, {"materialize_tf_tables": False}
        )
        == []
    )
    assert tf_mat == []


def test_p6_em_sessions_rules_prior_diffs_and_holdout_exact(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill final surviving mutants in _run_em_sessions, _resolve_rules, _run_prior_stage, _diff_level_pair, _diff_comparison_levels, discover_holdout_pair_files, and _parse_round_pair_token."""
    from types import SimpleNamespace

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_p6 (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_p6 VALUES (1,'Ada','Lee'),(2,'Ada','Lee');"
    )
    _, br1, _ = tr_mod._resolve_rules(
        con,
        {"p6": "src_p6"},
        {"blocking_rules_to_generate_predictions": ["l.fn = r.fn"], "training_rules": ["l.sn = r.sn"]},
        {"blocking": []},
        "em",
        [],
    )
    _, br2, _ = tr_mod._resolve_rules(
        con, {"p6": "src_p6"}, {}, {"blocking": ["l.fn = r.fn"], "training_rules": ["l.sn = r.sn"]}, "em", []
    )
    assert (br1, br2) == (["l.fn = r.fn"], ["l.fn = r.fn"])

    def _flaky_em(_lnk: Any, *, training_rule: str, **_kw: Any) -> Any:
        if training_rule == "fail":
            raise RuntimeError("boom")
        return SimpleNamespace()

    monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _flaky_em)
    monkeypatch.setattr(splink_training, "clamp_linker_probabilities", lambda _lnk: None)
    ctx_em = JobContext("j_p6_em", "train_em", {}, t_store, threading.Event())
    tr_mod._run_em_sessions(ctx_em, SimpleNamespace(), ["ok", "fail"], 1, 10, {})
    tr_mod._run_em_sessions(ctx_em, SimpleNamespace(), ["fail", "ok"], 0, 10, {})

    pr_calls: list[int] = []

    def _spy_pr(**_kw: Any) -> float:
        pr_calls.append(1)
        return 0.05

    monkeypatch.setattr(splink_training, "estimate_probability_two_random_records_match", _spy_pr)
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                Job(id="j_p6_pe", kind="train_em", status="running", params_json={}),
                Job(id="j_p6_pu", kind="train_u", status="running", params_json={}),
            ]
        )
        s.commit()
    ck_u = tmp_path / "u_pr.json"
    tr_mod._run_prior_stage(
        JobContext("j_p6_pe", "train_em", {}, t_store, threading.Event()),
        con,
        {"p6": "src_p6"},
        {},
        {},
        "em",
        "dedupe_only",
        "unique_id",
        42,
        {},
        tmp_path / "em_pr.json",
    )
    tr_mod._run_prior_stage(
        JobContext("j_p6_pu", "train_u", {}, t_store, threading.Event()),
        con,
        {"p6": "src_p6"},
        {},
        {},
        "u",
        "dedupe_only",
        "unique_id",
        42,
        {},
        ck_u,
    )
    assert pr_calls == []
    assert not ck_u.exists()

    dl1 = tr_mod._diff_level_pair({"m_probability": None, "u_probability": None}, {}, "fb")
    dl2 = tr_mod._diff_level_pair({}, {"m_probability": None, "u_probability": None}, "fb")
    assert dl1 is not None
    assert dl1["changed"] is True
    assert dl2 is not None
    assert dl2["changed"] is True
    l_comp = [
        {
            "output_column_name": "fn",
            "comparison_levels": [
                {"sql_condition": "a = b", "label_for_charts": "Same", "m_probability": 0.9, "u_probability": 0.1},
                {"sql_condition": "c = d", "label_for_charts": "Same", "m_probability": 0.5, "u_probability": 0.2},
            ],
        }
    ]
    r_comp = [
        {
            "output_column_name": "fn",
            "comparison_levels": [
                {"sql_condition": "a = b", "label_for_charts": "Same", "m_probability": 0.8, "u_probability": 0.1},
                {"sql_condition": "c = d", "label_for_charts": "Same", "m_probability": 0.5, "u_probability": 0.2},
            ],
        }
    ]
    cd = tr_mod.compute_model_parameter_diffs({"comparisons": l_comp}, {"comparisons": r_comp})
    assert [(lv["sql_condition"], lv["label"], lv["changed"]) for lv in cd["comparisons"][0]["levels"]] == [
        ("a = b", "Same", True),
        ("c = d", "Same", False),
    ]

    mv_h = ModelVersion(version="v1", kind="em", blocking_hash="bh_mv", settings_json={})
    assert tr_mod.discover_holdout_pair_files(con, t_store, mv_h, {"active_blocking_hash": "bh_cfg"})[0] == "bh_cfg"
    assert tr_mod.discover_holdout_pair_files(con, t_store, mv_h, {})[0] == "bh_mv"
    assert (
        tr_mod.discover_holdout_pair_files(con, t_store, mv_h, {"sources": [{"name": "p6"}], "blocking": []})[0]
        == "bh_mv"
    )
    assert tr_mod._parse_round_pair_token("s1:u1:u2", "d0", ["s1"]) is None
    assert tr_mod._parse_round_pair_token("other:u1", "d0", ["s1"]) == ("d0", "other", "d0", "u1")
    assert tr_mod._parse_round_pair_token("s1:u1:s2:u2", "d0", ["s1"]) == ("s1", "u1", "s2", "u2")


def test_holdout_benchmark_child_context_shares_cursors_for_cancellation(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _child_job_ctx shares _active_cursors and _cursor_lock with parent so parent.cancel() interrupts child cursors."""
    with t_store.get_sqlite_session() as s:
        s.add(Job(id="j_ho_can", kind="holdout_benchmark", status="running", params_json={"label_set_id": "ls_ho_can"}))
        s.add(LabelSet(id="ls_ho_can", name="Holdout Cancel", kind="holdout"))
        s.commit()

    parent_ctx = JobContext("j_ho_can", "holdout_benchmark", {"label_set_id": "ls_ho_can"}, t_store, threading.Event())
    interrupted: list[bool] = []
    shared_state: list[tuple[bool, bool, int]] = []

    def _fake_child_train(child_ctx: JobContext) -> None:
        cur = child_ctx.get_duckdb_cursor()
        try:
            orig_int = cur.interrupt

            def _spy_int() -> None:
                interrupted.append(True)
                orig_int()

            monkeypatch.setattr(cur, "interrupt", _spy_int)
            shared_state.append(
                (
                    child_ctx._active_cursors is parent_ctx._active_cursors,
                    child_ctx._cursor_lock is parent_ctx._cursor_lock,
                    parent_ctx.active_cursor_count,
                )
            )
            parent_ctx.cancel()
            cur.execute("SELECT 1")
        finally:
            cur.close()

    monkeypatch.setattr(tr_mod, "run_training_job", _fake_child_train)
    with pytest.raises(JobCancelledException):
        tr_mod.run_holdout_benchmark_job(parent_ctx)

    assert shared_state == [(True, True, 1)]
    assert interrupted == [True]
    assert parent_ctx.active_cursor_count == 0


def test_tf_column_overrides_force_true_over_pydantic_default_false(t_store: ProjectStore) -> None:
    """Verify T4-01 overrides Pydantic ComparisonLevel tf_adjustment=False when tf_adjustment_columns are requested."""
    from fused_engine.schemas import ComparisonConfig, ComparisonLevel

    cmp_cfg = ComparisonConfig(
        output_column_name="fn",
        comparison_levels=[
            ComparisonLevel(sql_condition='"fn_l" IS NULL OR "fn_r" IS NULL', is_null_level=True),
            ComparisonLevel(sql_condition='"fn_l" = "fn_r"'),
            ComparisonLevel(sql_condition="ELSE"),
        ],
    )
    dumped = cmp_cfg.model_dump()
    assert dumped["comparison_levels"][1]["tf_adjustment"] is False
    overridden = tr_mod._apply_tf_column_overrides(
        [dumped, {"column_name": "fn", "term_frequency_adjustments": False}], ["fn"]
    )
    assert overridden[0]["comparison_levels"][0]["tf_adjustment"] is False
    assert overridden[0]["comparison_levels"][1]["tf_adjustment"] is True
    assert overridden[0]["comparison_levels"][2]["tf_adjustment"] is False
    assert overridden[1]["term_frequency_adjustments"] is True

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_tf_ovr (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_tf_ovr VALUES (1,'Ada','Lee'),(2,'Ada','Lee'),(3,'Bob','Kim'),(4,'Bob','Fox');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "tf_ovr"}],
            "blocking": ["l.fn = r.fn"],
            "comparisons": [cmp_cfg.model_dump(), _exact("sn")],
        }
    )
    _run_job(
        t_store, "j_tf_ovr", "train_em", {"kind": "em", "tf_adjustment_columns": ["fn"], "materialize_tf_tables": True}
    )
    with t_store.get_sqlite_session() as s:
        mv = s.scalar(select(ModelVersion))
        assert mv is not None
        fn_cmp = next(c for c in mv.settings_json["comparisons"] if c["output_column_name"] == "fn")
        assert any(lv.get("tf_adjustment") or lv.get("tf_adjustment_column") for lv in fn_cmp["comparison_levels"])


def test_resolve_rules_and_em_coverage_normalize_lr_suffixed_training_rules(t_store: ProjectStore) -> None:
    """Verify T4-04 normalizes _l/_r-suffixed training_rules before table filtering and EM comparison coverage checks."""
    covered = tr_mod._ensure_em_comparison_coverage(
        ["first_name_l = first_name_r"],
        [{"output_column_name": "first_name"}, {"output_column_name": "surname"}],
        ["l.surname = r.surname"],
    )
    assert covered == ["first_name_l = first_name_r", "l.surname = r.surname"]

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_t404 (unique_id INT, first_name VARCHAR, surname VARCHAR, dob VARCHAR); INSERT INTO src_t404 VALUES (1,'Ada','Lee','1990'),(2,'Ada','Lee','1990');"
    )
    trs, brs, init_cnt = tr_mod._resolve_rules(
        con,
        {"t404": "src_t404"},
        {"training_rules": ["first_name_l = first_name_r"]},
        {"blocking": ["l.first_name = r.first_name"]},
        "em",
        [_exact("first_name"), _exact("surname"), _exact("dob")],
    )
    assert init_cnt == 1
    assert brs == ["l.first_name = r.first_name"]
    assert trs == ["l.first_name = r.first_name", 'l."surname" = r."surname" AND l."dob" = r."dob"']


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [
        ("record_sample_proportion", 1.5),
        ("record_sample_proportion", 2),
        ("record_sample_proportion", 0.0),
        ("record_sample_proportion", -0.1),
        ("record_sample_proportion", float("nan")),
        ("record_sample_proportion", float("inf")),
        ("record_sample_proportion", float("-inf")),
        ("record_sample_proportion", True),
        ("record_sample_proportion", False),
        ("record_sample_proportion", "0.5"),
        ("max_pairs", 0),
        ("max_pairs", -5),
        ("max_pairs", float("nan")),
        ("max_pairs", float("inf")),
        ("max_pairs", float("-inf")),
        ("max_pairs", True),
        ("max_pairs", False),
        ("max_pairs", "100"),
    ],
)
def test_validate_training_params_rejects_gt_one_non_finite_and_bools(
    t_store: ProjectStore, field: str, bad_val: object
) -> None:
    """Verify T4-05 rejects record_sample_proportion > 1.0, NaN/Inf, booleans, and non-positive max_pairs."""
    with pytest.raises(ValueError, match=field):
        tr_mod.validate_training_params({field: bad_val}, t_store)


@pytest.mark.asyncio
async def test_model_switch_and_delete_serialize_under_job_manager_condition(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PA1-A4-01 blocks model apply/rollback/delete on in-flight jobs or pending reservations and holds _condition during cleanup."""
    from fused_engine.jobs.manager import job_manager

    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=True, settings_json={"comparisons": []}),
                ModelVersion(version="v2", kind="em", applied=False, settings_json={"comparisons": []}),
            ]
        )
        s.commit()

    monkeypatch.setattr(job_manager, "has_store_jobs", lambda _st: True)
    for method, url in (
        ("POST", "/api/v1/training/models/v2/apply"),
        ("POST", "/api/v1/training/models/v2/rollback"),
        ("DELETE", "/api/v1/training/models/v2"),
    ):
        resp = await client.request(method, url)
        assert resp.status_code == 409
    monkeypatch.undo()

    fake_cond = threading.Condition()
    monkeypatch.setattr(job_manager, "_condition", fake_cond)
    monkeypatch.setattr(job_manager, "_pending_ids", {"pending_1"})
    monkeypatch.setattr(fake_cond, "wait_for", lambda _pred, timeout=None: False)
    pend_resp = await client.delete("/api/v1/training/models/v2")
    assert pend_resp.status_code == 409
    monkeypatch.undo()

    held_during_cleanup: list[bool] = []
    orig_cleanup = tr_router._cleanup_deleted_model

    def _spy_cleanup(st: ProjectStore, *vers: str) -> None:
        is_owned = getattr(job_manager._condition, "_is_owned", lambda: True)
        held_during_cleanup.append(bool(is_owned()))
        orig_cleanup(st, *vers)

    monkeypatch.setattr(tr_router, "_cleanup_deleted_model", _spy_cleanup)
    del_ok = await client.delete("/api/v1/training/models/v2")
    assert del_ok.status_code == 200
    assert held_during_cleanup == [True]


def test_submodule_exports_version_variants_cleanup_linker_and_sync_activated_store(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify PA1-A4-05, PA1-A4-06, PA2-A4-03, and PA4-A4-01 submodule split, version_variants, and store.update_config propagation."""
    from types import SimpleNamespace

    from fused_engine.training import model_registry, retrain, training_runner

    assert model_registry.save_model_version is tr_mod.save_model_version
    assert training_runner.run_training_job is tr_mod.run_training_job
    assert retrain.run_retrain_round_job is tr_mod.run_retrain_round_job
    assert tr_mod.version_variants("v3") == ["v3", "v0003", "3", "0003"]
    assert tr_mod.version_variants("3") == ["3", "v3", "v0003", "0003"]
    assert tr_mod.version_variants("v3", include_bare=False) == ["v3", "v0003"]
    assert tr_mod.version_variants("  ") == []
    assert tr_mod.is_finite_num(1.25) is True
    assert tr_mod.is_finite_num(True) is False
    assert tr_mod.is_finite_num(float("nan")) is False

    dropped: list[Any] = []
    monkeypatch.setattr(tr_mod, "drop_created_tables", lambda _c, lnk: dropped.append(lnk))
    fake_lnk = SimpleNamespace(_db_api=object())
    tr_mod.cleanup_linker_tables(object(), fake_lnk)
    assert dropped == [fake_lnk]

    (t_store.pairs_dir / "bh_v9").mkdir(parents=True, exist_ok=True)
    t_store.write_config({"custom_key": "keep_me", "active_model_version": "v0"})
    mv = ModelVersion(version="v9", kind="em", blocking_hash="bh_v9", applied=True, settings_json={})
    tr_mod._sync_activated_store(t_store, mv)
    cfg_after = t_store.read_config()
    assert cfg_after["custom_key"] == "keep_me"
    assert cfg_after["active_model_version"] == "v9"
    assert cfg_after["active_blocking_hash"] == "bh_v9"

    def _boom_cfg(_mut: Any) -> dict[str, Any]:
        raise OSError("disk full")

    monkeypatch.setattr(t_store, "update_config", _boom_cfg)
    caplog.clear()
    with pytest.raises(OSError, match="disk full"):
        tr_mod._sync_activated_store(t_store, mv)
    assert "Failed updating active_model_version='v9' in project config" in caplog.text


def test_f092_model_activation_and_save_are_atomic_single_transaction(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-092: _activate_target and save_model_version commit ModelVersion.applied and Meta.draft_config_json atomically."""
    # Arrange
    t_store.write_config({**t_store.read_config(), "active_model_version": "v1"})
    with t_store.get_sqlite_session() as s:
        mv1 = ModelVersion(version="v1", kind="em", blocking_hash="h1", applied=True, settings_json={"comparisons": []})
        mv2 = ModelVersion(
            version="v2",
            kind="labels",
            parent_version="v1",
            blocking_hash="h2",
            applied=False,
            settings_json={"comparisons": []},
        )
        s.add_all([mv1, mv2])
        s.commit()

    # Act: fail commit during activation -> neither applied nor draft_config_json may advance (zero split-brain)
    with t_store.get_sqlite_session() as s:
        target = s.get(ModelVersion, "v2")
        assert target is not None
        orig_commit = s.commit
        monkeypatch.setattr(s, "commit", _raiser(OSError("commit_failed")))
        with pytest.raises(OSError, match="commit_failed"):
            tr_mod._activate_target(s, t_store, target)
        monkeypatch.setattr(s, "commit", orig_commit)

    # Assert rollback left both SQLite rows consistent on v1
    with t_store.get_sqlite_session() as s:
        m1, m2 = s.get(ModelVersion, "v1"), s.get(ModelVersion, "v2")
        assert m1 is not None
        assert m2 is not None
        assert (m1.applied, m2.applied) == (True, False)
    assert t_store.read_config()["active_model_version"] == "v1"

    # Act: successful activation updates both in a single transaction without calling store.update_config
    monkeypatch.setattr(t_store, "update_config", _raiser(AssertionError("second config tx forbidden")))
    with t_store.get_sqlite_session() as s:
        target = s.get(ModelVersion, "v2")
        assert target is not None
        tr_mod._activate_target(s, t_store, target)
    assert t_store.read_config()["active_model_version"] == "v2"

    # Act: save_model_version(applied=True) also commits both atomically without a second config tx
    mv3 = tr_mod.save_model_version(None, t_store, {"comparisons": []}, {"kind": "em", "applied": True})
    assert mv3.version == "v3"
    assert t_store.read_config()["active_model_version"] == "v3"

    # Act / Assert: lock acquisition order strictly follows F-062 (_sqlite_lock -> _lock) in both save and activate
    events: list[str] = []

    class _TracingLock:
        def __init__(self, label: str, inner: Any) -> None:
            self._label, self._inner = label, inner

        def __enter__(self) -> None:
            events.append(self._label)
            self._inner.__enter__()

        def __exit__(self, *args: Any) -> None:
            self._inner.__exit__(*args)

    monkeypatch.setattr(t_store, "_sqlite_lock", _TracingLock("sqlite", t_store._sqlite_lock))
    monkeypatch.setattr(t_store, "_lock", _TracingLock("cfg", t_store._lock))
    tr_mod.save_model_version(None, t_store, {"comparisons": []}, {"kind": "em", "applied": True})
    assert events[:2] == ["sqlite", "cfg"]

    with t_store.get_sqlite_session() as s:
        v1_row = s.get(ModelVersion, "v1")
        assert v1_row is not None
        events.clear()
        tr_mod._activate_target(s, t_store, v1_row)
    assert events[:2] == ["sqlite", "cfg"]


def test_f102_training_ckpt_survives_reopen_and_recomputes_when_missing_or_corrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-102: train_ckpt survives clean_orphan_spills on reopen and missing/corrupt ckpt triggers clean recompute."""
    proj_dir = tmp_path / "f102_train"
    params = {"kind": "em"}
    with ProjectStore(proj_dir) as st1:
        st1.initialize_layout("F102Train")
        con = st1.get_duckdb_connection()
        con.execute(
            "CREATE TABLE src_t (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_t VALUES (1,'Ada','Smith'),(2,'Ada','Smith'),(3,'Bob','Jones'),(4,'Bob','Smyth')"
        )
        con.execute(f"COPY src_t TO '{(st1.sources_dir / 'src_t.parquet').as_posix()}' (FORMAT PARQUET)")
        st1.write_config(
            {
                **st1.read_config(),
                "sources": [{"name": "t"}],
                "link_mode": "dedupe_only",
                "blocking": ["l.sn = r.sn"],
                "comparisons": [_exact("sn"), _exact("fn")],
            }
        )
        with st1.get_sqlite_session() as s:
            s.add(Job(id="j_f102_tr", kind="train_em", status="running", params_json=params))
            s.commit()

        orig_em = tr_mod._run_em_sessions
        monkeypatch.setattr(tr_mod, "_run_em_sessions", _raiser(JobCancelledException("crash after u")))
        with pytest.raises(JobCancelledException, match="crash after u"):
            tr_mod.run_training_job(JobContext("j_f102_tr", "train_em", params, st1, threading.Event()))
        ckpt_file = st1.cache_dir / "checkpoints" / "train_ckpt_j_f102_tr.json"
        assert ckpt_file.is_file()

    # Reopen store (runs clean_orphan_spills wiping temp_dir) -> durable ckpt survives and u_estimation is not rerun
    monkeypatch.setattr(tr_mod, "_run_em_sessions", orig_em)
    with ProjectStore(proj_dir) as st2:
        st2.get_duckdb_connection()
        ckpt_file = st2.cache_dir / "checkpoints" / "train_ckpt_j_f102_tr.json"
        assert ckpt_file.is_file()
        monkeypatch.setattr(
            tr_mod, "estimate_u_using_random_sampling", _raiser(AssertionError("u must stay skipped across reopen"))
        )
        tr_mod.run_training_job(JobContext("j_f102_tr", "train_em", params, st2, threading.Event()))
        with st2.get_sqlite_session() as s:
            assert s.get(ModelVersion, "v1") is not None

        # Corrupt checkpoint on a second job -> _init_env unlinks it and u_estimation recomputes cleanly
        monkeypatch.undo()
        with st2.get_sqlite_session() as s:
            s.add(Job(id="j_f102_corrupt", kind="train_em", status="running", params_json=params))
            s.commit()
        monkeypatch.setattr(tr_mod, "_run_em_sessions", _raiser(JobCancelledException("pause_c")))
        with pytest.raises(JobCancelledException, match="pause_c"):
            tr_mod.run_training_job(JobContext("j_f102_corrupt", "train_em", params, st2, threading.Event()))
        corrupt_file = st2.cache_dir / "checkpoints" / "train_ckpt_j_f102_corrupt.json"
        corrupt_file.write_text("{bad json", encoding="utf-8")
        monkeypatch.setattr(tr_mod, "_run_em_sessions", orig_em)
        u_calls = 0
        orig_u = tr_mod.estimate_u_using_random_sampling

        def _spy_u(*a: Any, **kw: Any) -> Any:
            nonlocal u_calls
            u_calls += 1
            return orig_u(*a, **kw)

        monkeypatch.setattr(tr_mod, "estimate_u_using_random_sampling", _spy_u)
        tr_mod.run_training_job(JobContext("j_f102_corrupt", "train_em", params, st2, threading.Event()))
        assert u_calls == 1


def test_f102_missing_ckpt_after_em_done_reruns_both_u_and_em(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify F-102: deleting train_ckpt after both u_estimation and em_training are done re-runs both u_estimation and em_training on resume."""
    proj_dir = tmp_path / "f102_em_done"
    params = {"kind": "em"}
    with ProjectStore(proj_dir) as st:
        st.initialize_layout("F102EmDone")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE src_t (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_t VALUES (1,'Ada','Smith'),(2,'Ada','Smith'),(3,'Bob','Jones'),(4,'Bob','Smyth')"
        )
        con.execute(f"COPY src_t TO '{(st.sources_dir / 'src_t.parquet').as_posix()}' (FORMAT PARQUET)")
        st.write_config(
            {
                **st.read_config(),
                "sources": [{"name": "t"}],
                "link_mode": "dedupe_only",
                "blocking": ["l.sn = r.sn"],
                "comparisons": [_exact("sn"), _exact("fn")],
            }
        )
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_f102_em", kind="train_em", status="running", params_json=params))
            s.commit()

        # Run through u_estimation and em_training, then cancel right before save_model
        orig_save = tr_mod.save_model_version
        monkeypatch.setattr(tr_mod, "save_model_version", _raiser(JobCancelledException("crash before save")))
        with pytest.raises(JobCancelledException, match="crash before save"):
            tr_mod.run_training_job(JobContext("j_f102_em", "train_em", params, st, threading.Event()))
        ckpt_file = st.cache_dir / "checkpoints" / "train_ckpt_j_f102_em.json"
        assert ckpt_file.is_file()
        assert json.loads(ckpt_file.read_text(encoding="utf-8")).get("em_trained") is True

        # Delete checkpoint JSON while SQLite still marks both u_estimation and em_training as done
        ckpt_file.unlink()
        monkeypatch.setattr(tr_mod, "save_model_version", orig_save)
        counts = {"u": 0, "em": 0}
        orig_u, orig_em = tr_mod.estimate_u_using_random_sampling, tr_mod._run_em_sessions

        def _spy_u(*a: Any, **kw: Any) -> Any:
            counts["u"] += 1
            return orig_u(*a, **kw)

        def _spy_em(*a: Any, **kw: Any) -> Any:
            counts["em"] += 1
            return orig_em(*a, **kw)

        monkeypatch.setattr(tr_mod, "estimate_u_using_random_sampling", _spy_u)
        monkeypatch.setattr(tr_mod, "_run_em_sessions", _spy_em)
        tr_mod.run_training_job(JobContext("j_f102_em", "train_em", params, st, threading.Event()))
        assert counts == {"u": 1, "em": 1}
        with st.get_sqlite_session() as s:
            assert s.get(ModelVersion, "v1") is not None


def _seed_em_between_rows(con: Any) -> Any:
    con.execute("CREATE TABLE f_under_t (unique_id INT, b1 VARCHAR, b2 VARCHAR, dval VARCHAR, tgt VARCHAR)")
    rows = [
        (
            i,
            f"b1_{p}" if p < 24 else f"b1_diff_{i}",
            f"b2_{p}",
            f"dv_{i}" if p < 24 else f"dv_same_{p}",
            f"t_{p}" if (p % 5 != 0 or i % 2 == 0) else f"t_other_{i}",
        )
        for i in range(60)
        for p in (i // 2,)
    ]
    con.executemany("INSERT INTO f_under_t VALUES (?, ?, ?, ?, ?)", rows)
    comps: list[Any] = [cl.ExactMatch("b1"), cl.ExactMatch("b2"), cl.ExactMatch("dval"), cl.ExactMatch("tgt")]
    lnk = create_splink_linker(
        con,
        "f_under_t",
        {"link_type": "dedupe_only", "comparisons": comps, "max_iterations": 25},
        validate_settings=False,
    )
    return splink_training.estimate_u_using_random_sampling(lnk, max_pairs=2000, seed=42)


def test_run_em_sessions_preserves_unobserved_levels_and_f118_medians(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _run_em_sessions leaves unobserved/healthy sessions uncloned, preserving F-118 medians and f_under_t recovery."""
    with ProjectStore(tmp_path / "em_between_proj") as st:
        st.initialize_layout("EmBetween")
        con = st.get_duckdb_connection()
        lnk = _seed_em_between_rows(con)
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_em_between", kind="train_em", status="running", params_json={}))
            s.commit()
        ctx = JobContext("j_em_between", "train_em", {}, st, threading.Event())
        events: list[str] = []
        pre_clamp_sessions: list[int] = []
        orig_em, orig_clamp, orig_stab = (
            tr_mod.estimate_parameters_using_expectation_maximisation,
            splink_training.clamp_linker_probabilities,
            splink_training.stabilize_em_subfloor,
        )

        def _em_spy(*a: Any, **kw: Any) -> Any:
            events.append("em")
            return orig_em(*a, **kw)

        def _stab_spy(ln: Any) -> Any:
            out = orig_stab(ln)
            events.append("stab_clone" if out[2] else "stab_noop")
            return out

        def _clamp_spy(ln: Any) -> Any:
            pre_clamp_sessions.append(len(getattr(ln, "_em_training_sessions", ())))
            events.append("clamp")
            return orig_clamp(ln)

        with monkeypatch.context() as mp:
            mp.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _em_spy)
            mp.setattr(splink_training, "stabilize_em_subfloor", _stab_spy)
            mp.setattr(splink_training, "clamp_linker_probabilities", _clamp_spy)
            charts, trained = tr_mod._run_em_sessions(ctx, lnk, ["l.b1 = r.b1", "l.b2 = r.b2"], 2, 60, {})
        assert events == ["em", "stab_noop", "em", "clamp"]
        assert pre_clamp_sessions == [2]
        m_exact = {
            c.output_column_name: float(c._comparison_levels_excluding_null[0].m_probability or 0.0)
            for c in trained._settings_obj.comparisons
        }
        assert m_exact["b1"] == pytest.approx(0.80, abs=0.01)
        assert m_exact["dval"] == pytest.approx(0.20 / 1.10, abs=0.01)
        for comp in trained._settings_obj.comparisons:
            ms = [float(lv.m_probability or 0.0) for lv in comp._comparison_levels_excluding_null]
            assert sum(ms) == pytest.approx(1.0, abs=1e-9)
        assert m_exact["tgt"] == pytest.approx(0.7958, abs=0.02)
        vals = ((charts.get("parameter_estimate_comparisons_chart") or {}).get("data") or {}).get("values") or []
        assert {"b1", "b2", "dval", "tgt"} <= {v.get("comparison_name") for v in vals}
        assert len(charts.get("sessions", [])) == 2

        sentinel = object()
        monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", lambda ln, **_k: (None, ln))
        monkeypatch.setattr(splink_training, "clamp_linker_probabilities", lambda _ln: None)
        _, fallback_out = tr_mod._run_em_sessions(ctx, sentinel, ["l.b1 = r.b1", "l.b2 = r.b2"], 2, 10, {})
        assert fallback_out is sentinel


def _seed_f118_med_table(con: Any) -> list[Any]:
    con.execute("CREATE TABLE f118_med (unique_id INT, c1 VARCHAR, c2 VARCHAR, c3 VARCHAR)")
    med_rows = [
        (
            i,
            f"a_{p}" if p < 70 else f"ax_{i}",
            f"b_{p}" if p >= 30 else f"bx_{i}",
            f"z_{p}" if (p < 70 and p % 5 != 0) or (p >= 30 and p % 4 != 0) else f"zx_{i}",
        )
        for i in range(200)
        for p in (i // 2,)
    ]
    con.executemany("INSERT INTO f118_med VALUES (?, ?, ?, ?)", med_rows)
    return [cl.ExactMatch("c1"), cl.ExactMatch("c2"), cl.ExactMatch("c3")]


def test_f118_cross_session_median_parity(tmp_path: Path) -> None:
    """Verify F-118 exact native Splink cross-session median parity and session history retention."""
    with ProjectStore(tmp_path / "em_f118_proj") as st:
        st.initialize_layout("EmF118")
        con = st.get_duckdb_connection()
        med_comps = _seed_f118_med_table(con)
        lnk_f = create_splink_linker(
            con, "f118_med", {"link_type": "dedupe_only", "comparisons": med_comps}, validate_settings=False
        )
        lnk_n = create_splink_linker(
            con, "f118_med", {"link_type": "dedupe_only", "comparisons": med_comps}, validate_settings=False
        )
        lnk_f = splink_training.estimate_u_using_random_sampling(lnk_f, max_pairs=5000, seed=7)
        lnk_n.training.estimate_u_using_random_sampling(max_pairs=5000, seed=7)
        lnk_n.training.estimate_parameters_using_expectation_maximisation("l.c1 = r.c1", fix_u_probabilities=True)
        lnk_n.training.estimate_parameters_using_expectation_maximisation("l.c2 = r.c2", fix_u_probabilities=True)
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_f118_med", kind="train_em", status="running", params_json={}))
            s.commit()
        ctx = JobContext("j_f118_med", "train_em", {}, st, threading.Event())
        _, trained_med = tr_mod._run_em_sessions(ctx, lnk_f, ["l.c1 = r.c1", "l.c2 = r.c2"], 2, 200, {})
        c3_fused = trained_med._settings_obj.comparisons[2]._comparison_levels_excluding_null[0]
        c3_native = lnk_n._settings_obj.comparisons[2]._comparison_levels_excluding_null[0]
        assert len(trained_med._em_training_sessions) == 2
        assert len(c3_fused._trained_m_probabilities) == 2
        assert float(c3_fused.m_probability or 0.0) == pytest.approx(float(c3_native.m_probability or 0.0), abs=1e-9)


def test_subfloor_stabilization_reconcile_and_pec_dedup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify genuine <1e-6 subfloor stabilization, reconcile_em_session_medians, and >=3 PEC key dedup."""
    with ProjectStore(tmp_path / "em_sub_proj") as st:
        st.initialize_layout("EmSub")
        con = st.get_duckdb_connection()
        med_comps = _seed_f118_med_table(con)
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_sub", kind="train_em", status="running", params_json={}))
            s.commit()
        ctx = JobContext("j_sub", "train_em", {}, st, threading.Event())
        comp_sub = {
            "output_column_name": "sub",
            "comparison_levels": [
                {"sql_condition": '"c1_l" = "c1_r"', "m_probability": 1e-12, "u_probability": 0.01},
                {"sql_condition": "ELSE", "m_probability": 1.0 - 1e-12, "u_probability": 0.99},
            ],
        }
        sub_lnk = create_splink_linker(
            con,
            "f118_med",
            {"link_type": "dedupe_only", "comparisons": [comp_sub, cl.ExactMatch("c2"), cl.ExactMatch("c3")]},
            validate_settings=False,
        )
        sub_lnk._settings_obj.comparisons[0]._comparison_levels_excluding_null[0]._m_probability = 1e-12
        sub_lnk._settings_obj.comparisons[0]._comparison_levels_excluding_null[1]._m_probability = 1.0 - 1e-12
        lnk_sub, _, did = splink_training.stabilize_em_subfloor(sub_lnk)
        assert did is True
        assert float(
            lnk_sub._settings_obj.comparisons[0]._comparison_levels_excluding_null[0].m_probability or 0.0
        ) == pytest.approx(1e-6, abs=1e-12)

        c3_post = splink_training.estimate_u_using_random_sampling(
            create_splink_linker(
                con, "f118_med", {"link_type": "dedupe_only", "comparisons": med_comps}, validate_settings=False
            ),
            max_pairs=5000,
            seed=7,
        )
        c3_post.training.estimate_parameters_using_expectation_maximisation("l.c2 = r.c2", fix_u_probabilities=True)
        c3_lvs = c3_post._settings_obj.comparisons[2]._comparison_levels_excluding_null
        med_c3_0 = (0.90 + float(c3_lvs[0].m_probability or 0.0)) / 2.0
        other_c3_1 = float(c3_lvs[1].m_probability or 0.0)
        expected_c3 = med_c3_0 / (med_c3_0 + other_c3_1)
        reconciled = splink_training.reconcile_em_session_medians(c3_post, {("c3", 0, "m"): [0.90]})
        rec_c3 = reconciled._settings_obj.comparisons[2]._comparison_levels_excluding_null
        assert float(rec_c3[0].m_probability or 0.0) == pytest.approx(expected_c3, abs=1e-9)
        assert float(rec_c3[0].m_probability or 0.0) + float(rec_c3[1].m_probability or 0.0) == pytest.approx(
            1.0, abs=1e-9
        )

        # Exercise _run_em_sessions mid-loop clone + reconcile_em_session_medians + _pec_key >=3 dedup together
        prior_spy_cnt = {"calls": 0}
        orig_rec = splink_training.reconcile_em_session_medians

        def _rec_spy(ln: Any, ps: Any) -> Any:
            prior_spy_cnt["calls"] += 1
            return orig_rec(ln, ps)

        monkeypatch.setattr(splink_training, "reconcile_em_session_medians", _rec_spy)
        sub_trained_lnk = splink_training.estimate_u_using_random_sampling(
            create_splink_linker(
                con, "f118_med", {"link_type": "dedupe_only", "comparisons": med_comps}, validate_settings=False
            ),
            max_pairs=5000,
            seed=7,
        )
        monkeypatch.setattr(splink_training, "stabilize_em_subfloor", lambda ln: (ln, {("c3", 0, "m"): [0.90]}, True))
        tr_mod._run_em_sessions(ctx, sub_trained_lnk, ["l.c1 = r.c1", "l.c2 = r.c2"], 2, 200, {})
        assert prior_spy_cnt["calls"] == 1

        # Verify _merge_prior_pec dedups by comparison_level_label / comparison_vector_value on >=3 sessions
        r0 = {
            "comparison_name": "c3",
            "comparison_level_label": "Exact match",
            "comparison_vector_value": 1,
            "estimate_description": "s0",
            "m_or_u": "m",
        }
        r0_b = {
            "comparison_name": "c3",
            "comparison_level_label": "All other",
            "comparison_vector_value": 0,
            "estimate_description": "s0",
            "m_or_u": "m",
        }
        r1 = {**r0, "estimate_description": "s1"}
        r2 = {**r0, "estimate_description": "s2"}
        from fused_engine.training import training_runner as tr_runner

        pec_spec: dict[str, Any] = {"data": {"values": ["non-mapping", r2]}}
        tr_runner._merge_prior_pec(pec_spec, [r0, r0_b, r0, r1, r0_b])
        assert len(pec_spec["data"]["values"]) == 5
        assert pec_spec["data"]["values"][-1] == r2
        pec_noop: dict[str, Any] = {"data": {"values": [r0]}}
        tr_runner._merge_prior_pec(pec_noop, [r0])
        assert pec_noop["data"]["values"] == [r0]


def test_trained_prob_snapshots_and_clamp_subfloor_edges() -> None:
    """Kill edge-branch mutants in trained_prob_snapshots and _clamp_subfloor_levels."""
    from types import SimpleNamespace

    from fused_engine import splink_layer
    from fused_engine.splink_layer.em import probabilities as em_prob

    compat = splink_layer._compat
    assert compat._finite_prob_list("not-a-list") == []
    assert compat._finite_prob_list(
        [1, {"probability": True}, {"probability": float("nan")}, {"probability": 0.4}]
    ) == [0.4]
    lv_ok = SimpleNamespace(
        is_null_level=False,
        _m_probability=1e-6,
        _u_probability=1e-6,
        _trained_m_probabilities=[{"probability": 0.5}],
        _trained_u_probabilities=[{"probability": 0.1}],
    )
    lv_high = SimpleNamespace(
        is_null_level=False,
        _m_probability=0.5,
        _u_probability=0.5,
        _trained_m_probabilities=None,
        _trained_u_probabilities=None,
    )
    lv_u_sub = SimpleNamespace(
        is_null_level=False,
        _m_probability=0.5,
        _u_probability=5e-7,
        _trained_m_probabilities=None,
        _trained_u_probabilities=None,
    )
    fake_lnk = SimpleNamespace(
        _settings_obj=SimpleNamespace(
            comparisons=[
                SimpleNamespace(output_column_name="", _comparison_levels_excluding_null=[lv_u_sub]),
                SimpleNamespace(output_column_name="ok_boundary", _comparison_levels_excluding_null=[lv_ok, lv_high]),
                SimpleNamespace(output_column_name="u_sub", _comparison_levels_excluding_null=[lv_u_sub]),
            ]
        )
    )
    snaps, subs = compat.trained_prob_snapshots(fake_lnk)
    assert snaps == {("ok_boundary", 0, "m"): [0.5], ("ok_boundary", 0, "u"): [0.1]}
    assert subs == {"u_sub"}

    assert em_prob._clamp_subfloor_levels({"output_column_name": "x"}) == {"output_column_name": "x"}
    comp_mixed = {
        "output_column_name": "mix",
        "comparison_levels": [
            {"is_null_level": True, "sql_condition": "NULL"},
            {"sql_condition": "A", "m_probability": 0.2, "fix_m_probability": True, "u_probability": 1e-9},
            {"sql_condition": "B", "m_probability": None, "u_probability": 1e-9},
            {"sql_condition": "C", "m_probability": 1e-9, "u_probability": 0.5},
            {"sql_condition": "ELSE", "m_probability": 1e-9, "u_probability": 0.5, "fix_u_probability": True},
        ],
    }
    lvs_m = em_prob._clamp_subfloor_levels(comp_mixed)["comparison_levels"]
    assert lvs_m[0]["is_null_level"] is True
    assert lvs_m[1]["m_probability"] == pytest.approx(0.2)
    assert lvs_m[1]["u_probability"] == pytest.approx(1e-6)
    assert lvs_m[2]["m_probability"] is None
    assert lvs_m[2]["u_probability"] == pytest.approx(1e-6)
    assert lvs_m[3]["m_probability"] == pytest.approx(1e-6)
    assert lvs_m[4]["m_probability"] == pytest.approx(1e-6)
    assert lvs_m[4]["u_probability"] == pytest.approx(0.5)
    comp_at_floor = {
        "output_column_name": "floor",
        "comparison_levels": [
            {"sql_condition": "A", "m_probability": 1e-6, "u_probability": 0.5},
            {"sql_condition": "ELSE", "m_probability": 1.0 - 1e-6, "u_probability": 0.5},
        ],
    }
    assert em_prob._clamp_subfloor_levels(comp_at_floor) == comp_at_floor


def test_stabilize_reconcile_and_pec_edge_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill edge-branch mutants in stabilize_em_subfloor, reconcile_em_session_medians, and _pec_* helpers."""
    from types import SimpleNamespace

    from fused_engine import splink_layer
    from fused_engine.splink_layer.em import probabilities as em_prob
    from fused_engine.training import training_runner as tr_runner

    compat = splink_layer._compat
    fake_lnk: Any = SimpleNamespace(_settings_obj=SimpleNamespace(comparisons=[]))
    with monkeypatch.context() as mp:
        mp.setattr(compat, "trained_prob_snapshots", lambda _l, _e: ({"k": [0.1]}, {"mix"}))
        mp.setattr(compat, "linker_settings_dict", lambda _l: {"comparisons": "not-list"})
        assert em_prob.stabilize_em_subfloor(fake_lnk) == (fake_lnk, {}, False)

        fixed_comp = {
            "output_column_name": "mix",
            "comparison_levels": [{"sql_condition": "A", "m_probability": 1e-9, "fix_m_probability": True}],
        }
        mp.setattr(compat, "linker_settings_dict", lambda _l: {"comparisons": [fixed_comp]})
        assert em_prob.stabilize_em_subfloor(fake_lnk) == (fake_lnk, {}, False)

    assert em_prob.reconcile_em_session_medians(fake_lnk, {}) is fake_lnk
    with monkeypatch.context() as mp:
        mp.setattr(
            compat,
            "trained_prob_snapshots",
            lambda _l, _e: (
                {("c1", 0, "m"): [0.4], ("c1", 0, "u"): [0.2], ("c1", 1, "m"): [0.6], ("c1", 1, "u"): [0.8]},
                set(),
            ),
        )
        assert em_prob.reconcile_em_session_medians(fake_lnk, {("other", 0, "m"): [0.8]}) is fake_lnk
        mp.setattr(
            compat,
            "linker_settings_dict",
            lambda _l: {
                "comparisons": [
                    {
                        "output_column_name": "c1",
                        "comparison_levels": [
                            {"is_null_level": True},
                            {"m_probability": 0.4, "u_probability": 0.2},
                            {"m_probability": 0.6, "u_probability": 0.8},
                        ],
                    },
                    {"output_column_name": "untouched", "comparison_levels": "bad"},
                ]
            },
        )
        captured: dict[str, Any] = {}

        def _fake_clone(_l: Any, **kw: Any) -> Any:
            captured.update(kw)
            return fake_lnk

        mp.setattr(compat, "clone_linker_with_settings", _fake_clone)
        em_prob.reconcile_em_session_medians(
            fake_lnk, {("c1", 0, "m"): [0.8], ("c1", 0, "u"): [0.6], ("c1", 1, "m"): [0.2], ("c1", 1, "u"): [0.4]}
        )
        c1_lvs = captured["comparisons"][0]["comparison_levels"]
        assert c1_lvs[1]["m_probability"] == pytest.approx(0.6)
        assert c1_lvs[2]["m_probability"] == pytest.approx(0.4)
        assert c1_lvs[1]["u_probability"] == pytest.approx(0.4)
        assert c1_lvs[2]["u_probability"] == pytest.approx(0.6)

        # When all shared levels are fixed or already at median, patched == comps and no clone happens
        fixed_shared = [
            {
                "output_column_name": "c1",
                "comparison_levels": [
                    {"m_probability": 0.4, "fix_m_probability": True, "u_probability": 0.2, "fix_u_probability": True}
                ],
            }
        ]
        mp.setattr(compat, "linker_settings_dict", lambda _l: {"comparisons": fixed_shared})
        captured.clear()
        assert (
            em_prob.reconcile_em_session_medians(fake_lnk, {("c1", 0, "m"): [0.8], ("c1", 0, "u"): [0.6]}) is fake_lnk
        )
        assert captured == {}

    assert tr_runner._pec_values(object()) == []
    vis_none = SimpleNamespace(visualisations=SimpleNamespace(parameter_estimate_comparisons_chart=lambda: None))
    assert tr_runner._pec_values(vis_none) == []
    vis_bad = SimpleNamespace(
        visualisations=SimpleNamespace(
            parameter_estimate_comparisons_chart=lambda: SimpleNamespace(chart_dict={"data": {"values": "bad"}})
        )
    )
    assert tr_runner._pec_values(vis_bad) == []
    vis_ok = SimpleNamespace(
        visualisations=SimpleNamespace(
            parameter_estimate_comparisons_chart=lambda: SimpleNamespace(
                chart_dict={"data": {"values": ["bad-item", {"comparison_name": "a", "m_or_u": "m"}]}}
            )
        )
    )
    assert tr_runner._pec_values(vis_ok) == [{"comparison_name": "a", "m_or_u": "m"}]
    pec_nonlist: dict[str, Any] = {"data": {"values": "bad"}}
    tr_runner._merge_prior_pec(pec_nonlist, [{"comparison_name": "a"}])
    assert isinstance(pec_nonlist["data"]["values"], list)
    tr_runner._merge_prior_pec(pec_nonlist, [])
    tr_runner._merge_prior_pec({"data": "bad"}, [{"comparison_name": "a"}])


def test_pr43_68_69_88_100_em_retry_tf_default_single_col_coverage_and_param_diffs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR43-68/69/88/100: sparse probe fallback to 1.0, TF-aware EM default, 2-comparison coverage, null & extreme param diffs."""
    import math

    # PR43-68: _resolve_em_rule_max_pairs retries at 1.0 when sparse em_prop returns 0.0
    seen_props: list[float] = []

    def _probe(_lnk: Any, _rule: str, prop: float) -> float:
        seen_props.append(prop)
        return 0.0 if prop < 1.0 else 4000.0

    monkeypatch.setattr(splink_training, "probe_em_rule_pair_count", _probe)
    assert tr_mod._resolve_em_rule_max_pairs(None, "l.a = r.a", None, 0.05) == 10
    assert seen_props == [0.05, 1.0]

    # PR43-88: 2-comparison single-column model synthesizes single-column fallback EM rule
    cov2 = tr_mod._ensure_em_comparison_coverage(
        ["l.first_name = r.first_name"], [{"output_column_name": "first_name"}, {"output_column_name": "surname"}], []
    )
    assert cov2 == ["l.first_name = r.first_name", 'l."surname" = r."surname"']

    # PR43-100: null levels with stale m/u yield weight_delta == 0.0; extreme ratios stay finite
    left_s = {
        "comparisons": [
            {
                "output_column_name": "email",
                "comparison_levels": [
                    {
                        "sql_condition": "email_l IS NULL",
                        "is_null_level": True,
                        "m_probability": 0.2,
                        "u_probability": 0.8,
                    },
                    {"sql_condition": "email_l = email_r", "m_probability": 1e300, "u_probability": 1e-300},
                ],
            }
        ]
    }
    right_s = {
        "comparisons": [
            {
                "output_column_name": "email",
                "comparison_levels": [
                    {
                        "sql_condition": "email_l IS NULL",
                        "is_null_level": True,
                        "m_probability": 0.9,
                        "u_probability": 0.1,
                    },
                    {"sql_condition": "email_l = email_r", "m_probability": 1e250, "u_probability": 1e-250},
                ],
            }
        ]
    }
    diff = tr_mod.compute_model_parameter_diffs(left_s, right_s)
    lvs = diff["comparisons"][0]["levels"]
    assert lvs[0]["weight_left"] == 0.0
    assert lvs[0]["weight_right"] == 0.0
    assert lvs[0]["weight_delta"] == 0.0
    assert math.isfinite(lvs[1]["weight_left"])
    assert math.isfinite(lvs[1]["weight_right"])
    assert math.isfinite(lvs[1]["weight_delta"])


def test_training_runner_quarantine_prior_and_uid_mutants(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill surviving mutants in training_runner.py (quarantine, prior kind, uid fallback, applied default)."""
    from fused_engine.errors import FuseProblemError
    from fused_engine.storage.models import ReviewRound

    with t_store.get_sqlite_session() as s:
        s.add_all(
            [ModelVersion(version="v0", kind="em", settings_json={}), LabelSet(id="ls_q", name="Q", kind="human")]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ho4b",
                    label_set_id="ls_q",
                    model_in_version="v0",
                    status="completed",
                    metrics_delta_json={"kind": "holdout_4band"},
                ),
                ReviewRound(
                    id="rr_zzz",
                    label_set_id="ls_q",
                    model_in_version="v0",
                    status="completed",
                    metrics_delta_json={"kind": "zzz"},
                ),
            ]
        )
        s.commit()

    with pytest.raises(FuseProblemError):
        tr_mod.validate_training_params({"round_id": "rr_ho4b"}, t_store)
    tr_mod.validate_training_params({"round_id": "rr_zzz"}, t_store)

    assert tr_mod._resolve_em_proportion(100, {"record_sample_proportion": 0.1}) == pytest.approx(0.1)
    assert tr_mod._resolve_em_proportion(100, {"record_sample_proportion": 0.095}) == pytest.approx(0.1)

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_trm (unique_id INT, custom_id INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_trm VALUES (1,10,'Ada','Lee'),(2,20,'Ada','Lee'),(3,30,'Bob','Kim');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "trm"}],
            "unique_id_column_name": "custom_id",
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )

    probe_calls: list[float] = []

    def _spy_probe(_l: Any, _r: Any, p: float) -> float:
        probe_calls.append(p)
        return 100.0

    monkeypatch.setattr(splink_training, "probe_em_rule_pair_count", _spy_probe)
    monkeypatch.setattr(splink_training, "estimate_probability_two_random_records_match", lambda **_kw: 0.04)
    monkeypatch.setattr(tr_mod, "estimate_u_using_random_sampling", _raiser(AssertionError("u must not run for prior")))
    _run_job(t_store, "j_prior_nonint", "train_prior", {"kind": "".join(["pri", "or"])})
    assert probe_calls == []
    with t_store.get_sqlite_session() as s:
        mv_p = s.get(ModelVersion, "v1")
        assert mv_p is not None
        assert mv_p.settings_json["unique_id_column_name"] == "custom_id"
        assert mv_p.settings_json["probability_two_random_records_match"] == pytest.approx(0.04)


def test_training_runner_em_widen_and_ckpt_mutants(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving mutants in training_runner.py (applied default, 1-tuple EM return, widen > uid, non-dict ckpt)."""
    from fused_engine.training import training_runner as tr_runner

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_trm2 (unique_id INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_trm2 VALUES (1,'Ada','Lee'),(2,'Ada','Lee'),(3,'Bob','Kim');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "trm2"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )

    stage_calls: list[bool] = []
    orig_mark = t_store.mark_stage_done

    def _spy_mark(st: Any, *, invalidate_downstream: bool = True) -> None:
        stage_calls.append(invalidate_downstream)
        orig_mark(st, invalidate_downstream=invalidate_downstream)

    monkeypatch.setattr(t_store, "mark_stage_done", _spy_mark)
    monkeypatch.setattr(tr_mod, "estimate_u_using_random_sampling", lambda _l, **_k: None)
    monkeypatch.setattr(splink_training, "clamp_linker_probabilities", lambda _l: None)
    monkeypatch.setattr(tr_mod, "_run_em_sessions", lambda *_a, **_k: ({"sessions": []},))
    _run_job(t_store, "j_em_def_applied", "train_em", {"kind": "em", "record_sample_proportion": 1.0})
    assert stage_calls[-1] is True

    widened: list[str] = []

    def _spy_widen(_c: Any, tbls: dict[str, str], _tv: list[str], **kw: Any) -> dict[str, str]:
        widened.append(str(kw.get("uid_col")))
        return tbls

    monkeypatch.setattr(tr_mod, "prepare_widened_multisource_views", _spy_widen)
    tr_runner._prepare_training_linker_inputs(
        con,
        {"comparisons": [_exact("sn")], "blocking": ["l.sn = r.sn"]},
        {"trm2": "src_trm2"},
        {"trm2": "src_trm2"},
        [],
        {},
        "em",
        "dedupe_only",
        "a_uid",
        None,
        {"settings_dict": {"unique_id_column_name": "z_uid", "comparisons": [_exact("sn")]}},
    )
    assert widened == ["z_uid"]

    ckpt = t_store.cache_dir / "checkpoints" / "train_ckpt_j_bad_ckpt.json"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text("[1, 2, 3]", encoding="utf-8")
    with t_store.get_sqlite_session() as s:
        s.add(Job(id="j_bad_ckpt", kind="train_prior", status="running", params_json={"kind": "prior"}))
        s.commit()
    ctx_b = JobContext("j_bad_ckpt", "train_prior", {"kind": "prior"}, t_store, threading.Event())
    con_b, *_rest, saved_b = tr_mod._init_env(ctx_b, {"kind": "prior"}, "train_ckpt", "training")
    try:
        assert saved_b == {}
        assert not ckpt.exists()
    finally:
        con_b.close()


def test_model_registry_mutant_kills(t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving mutants in model_registry.py (write_json_atomic, Meta bootstrap, rollback, _sync_activated_store, _resolve_ckpt_dir)."""
    from types import SimpleNamespace

    from fused_engine.storage.models import Meta
    from fused_engine.training import model_registry as mr_mod

    with pytest.raises(TypeError):
        tr_mod.write_json_atomic(tmp_path / "unserializable.json", {"bad": object()})

    # Remove Meta(id=1) so _stage_active_model_config creates Meta(id=1) cleanly; first model with empty meta defaults applied=True
    with t_store.get_sqlite_session() as s:
        s.query(Meta).delete()
        s.commit()
    mv1 = tr_mod.save_model_version(None, t_store, {"comparisons": []})
    assert mv1.version == "v1"
    assert mv1.applied is True
    assert t_store.read_config()["active_model_version"] == "v1"

    # Non-interned target_version in rollback_model_version + missing applied model guard
    mv2 = tr_mod.save_model_version(None, t_store, {"comparisons": []}, {"applied": True, "parent_version": "v1"})
    assert mv2.applied is True
    with t_store.get_sqlite_session() as s:
        v1_nonint = "".join(["v", "1"])
        rolled = tr_mod.rollback_model_version(s, t_store, target_version=v1_nonint)
        assert rolled.version == "v1"
        for mv in s.scalars(select(ModelVersion)):
            mv.applied = False
        s.commit()
        with pytest.raises(tr_mod.ModelVersionRollbackError, match="no parent"):
            tr_mod.rollback_model_version(s, t_store)

    # _commit_model_version_tx rolls back and re-raises on session.commit failure
    with t_store.get_sqlite_session() as s:
        monkeypatch.setattr(s, "commit", _raiser(OSError("commit_boom")))
        with pytest.raises(OSError, match="commit_boom"):
            tr_mod.save_model_version(s, t_store, {"comparisons": []})
        monkeypatch.undo()

    # Fake store with read_config only (no write_config) and missing in_memory attr
    ro_store = SimpleNamespace(read_config=dict)
    assert mr_mod._update_store_active_model(cast("Any", ro_store), "v1", "bh", has_target_pdir=False) == {}
    assert mr_mod._target_blocking_dir_info(cast("Any", SimpleNamespace()), mv1)[2] is False

    # _sync_activated_store resolves scored parquets via cfg active_blocking_hash AND via wildcard when both hashes empty
    pq_dir = t_store.pairs_dir / "bh_cfg" / "scored" / "v1"
    pq_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": [1, 2], "unique_id_r": [3, 4]}), pq_dir / "part_0.parquet")
    t_store.write_config({**t_store.read_config(), "active_blocking_hash": "bh_cfg"})
    tr_mod._sync_activated_store(t_store, ModelVersion(version="v1", blocking_hash="initial", settings_json={}))
    assert t_store.get_table_count("scored_pairs") == 2

    t_store.write_config({"sources": []})
    pq_wild = t_store.pairs_dir / "bh_wild" / "scored" / "v9"
    pq_wild.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": [1, 2, 3], "unique_id_r": [4, 5, 6]}), pq_wild / "part_0.parquet")
    tr_mod._sync_activated_store(t_store, ModelVersion(version="v9", blocking_hash="", settings_json={}))
    assert t_store.get_table_count("scored_pairs") == 3

    # _resolve_ckpt_dir when in_memory=False and cache_dir=None falls back to project_dir / "cache" / "checkpoints"
    stub_store = SimpleNamespace(in_memory=False, cache_dir=None, project_dir=tmp_path / "proj_ck")
    assert mr_mod._resolve_ckpt_dir(stub_store) == tmp_path / "proj_ck" / "cache" / "checkpoints"


def test_holdout_benchmark_mutant_kills(t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving mutants in holdout_benchmark.py (settings blocking fallback, cutpoint[0], blocked_pairs, on-disk candidates, auto labelset)."""
    from fused_engine.storage.models import ReviewRound

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_hbm (unique_id INT, fn VARCHAR); INSERT INTO src_hbm VALUES (1,'Ada'),(2,'Ada');")
    mv = ModelVersion(
        version="v1",
        kind="em",
        blocking_hash="initial",
        applied=True,
        settings_json={"blocking_rules_to_generate_predictions": ["l.fn = r.fn"], "comparisons": [_exact("fn")]},
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "hbm"}, {"name": "extra_src", "table": "t_extra"}],
            "link_mode": "dedupe_only",
            "comparisons": [_exact("fn")],
        }
    )
    t_store.update_table_count("t_extra", 55)
    bhash, _, _ = tr_mod.discover_holdout_pair_files(con, t_store, mv, {})
    assert bhash not in ("", "initial")

    with t_store.get_sqlite_session() as s:
        s.add_all(
            [mv, LabelSet(id="ls_ho_mk", name="HO", kind="holdout"), LabelSet(id="ls_au_mk", name="AU", kind="auto")]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(id="rr_au_keep", label_set_id="ls_au_mk", model_in_version="v1", status="in_progress"),
                Job(
                    id="j_hbm_mk", kind="holdout_benchmark", status="running", params_json={"label_set_id": "ls_ho_mk"}
                ),
            ]
        )
        s.commit()

    # On-disk persist_holdout_sample_round writes round_<id>_candidates.parquet, keeps auto round active, and fills fallback source count
    monkeypatch.setattr(
        tr_mod,
        "sample_holdout_bands",
        lambda *_a, **_kw: {
            "record_ids": ["hbm:::1:::hbm:::2"],
            "pairs": [{"uid_l": "1", "uid_r": "2", "canon_src_l": "hbm", "canon_src_r": "hbm", "match_weight": 1.0}],
            "cutpoints": [-4.0, 0.0, 4.0],
            "N_h": {"band_0": 1},
            "n_sampled": {"band_0": 1},
            "pair_band": {"hbm:::1:::hbm:::2": "band_0"},
        },
    )
    rr_disk, _ = tr_mod.persist_holdout_sample_round(
        con, t_store, label_set_id="ls_ho_mk", model_version="v1", blocked_src="b", scored_src="s"
    )
    assert (t_store.project_dir / "review" / f"round_{rr_disk.id}_candidates.parquet").is_file()
    assert (rr_disk.metrics_delta_json or {})["source_row_counts"]["extra_src"] == 55
    with t_store.get_sqlite_session() as s:
        au_rr = s.get(ReviewRound, "rr_au_keep")
        assert au_rr is not None
        assert au_rr.status == "in_progress"

    # run_holdout_benchmark_job: sfiles with .score_floor=-1.0 covers cuts[1]=0.0 but NOT cuts[0]=-4.0 -> triggers predict
    sc_dir = tmp_path / "sc_partial"
    sc_dir.mkdir(parents=True, exist_ok=True)
    (sc_dir / ".score_floor").write_text("-1.0", encoding="utf-8")
    sc_pq = sc_dir / "scored_partial.parquet"
    pq.write_table(pa.table({"match_weight": [0.0, 2.0]}), sc_pq)
    pred_calls: list[dict[str, Any]] = []
    seen_blocked_srcs: list[Any] = []
    monkeypatch.setattr(tr_mod, "discover_holdout_pair_files", lambda *_a: ("bh_x", [tmp_path / "b.parquet"], [sc_pq]))
    monkeypatch.setattr(tr_mod, "run_predict_job", lambda c: pred_calls.append(dict(c.params)))
    monkeypatch.setattr(
        tr_mod, "persist_holdout_sample_round", lambda _c, _s, **kw: seen_blocked_srcs.append(kw["blocked_src"])
    )
    tr_mod.run_holdout_benchmark_job(
        JobContext("j_hbm_mk", "holdout_benchmark", {"label_set_id": "ls_ho_mk"}, t_store, threading.Event())
    )
    assert len(pred_calls) == 1
    assert pred_calls[0]["score_floor"] == pytest.approx(-4.0)

    # Empty bfiles with vs without blocked_pairs table
    sc_full = tmp_path / "scored_full.parquet"
    pq.write_table(pa.table({"match_weight": [-4.0, 2.0]}), sc_full)
    monkeypatch.setattr(tr_mod, "discover_holdout_pair_files", lambda *_a: ("bh_x", [], [sc_full]))
    tr_mod.run_holdout_benchmark_job(
        JobContext("j_hbm_mk", "holdout_benchmark", {"label_set_id": "ls_ho_mk"}, t_store, threading.Event())
    )
    assert seen_blocked_srcs[-1] is None
    con.execute("CREATE TABLE blocked_pairs (unique_id_l INT, unique_id_r INT)")
    tr_mod.run_holdout_benchmark_job(
        JobContext("j_hbm_mk", "holdout_benchmark", {"label_set_id": "ls_ho_mk"}, t_store, threading.Event())
    )
    assert seen_blocked_srcs[-1] == "blocked_pairs"


def test_training_runner_quarantine_and_u_mutant_kills(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill surviving quarantine, u-estimation, and save-model mutants in training_runner.py."""
    import fused_engine.training.training_runner as tr_runner

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_tr (rec_id INT, id INT, fn VARCHAR); INSERT INTO src_tr VALUES (1, 10, 'Ada'), (2, 20, 'Ada')"
    )
    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_gold", name="Gold", kind="gold"))
        s.commit()
    tr_mod.validate_training_params({"kind": "retrain_round", "label_set_id": "ls_gold"}, t_store)
    assert tr_runner._resolve_em_proportion(1, {"record_sample_proportion": 0.5}) == 1.0

    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "tr"}],
            "unique_id_column_name": "rec_id",
            "blocking": ["l.fn = r.fn"],
            "comparisons": [_exact("fn")],
        }
    )
    seen_val_flags: list[bool] = []
    seen_uid_cols: list[str] = []

    def _spy_create(*args: Any, **kwargs: Any) -> Any:
        seen_val_flags.append(bool(kwargs.get("validate_settings")))
        seen_uid_cols.append(str((kwargs.get("settings") or {}).get("unique_id_column_name") or ""))
        return create_splink_linker(*args, **kwargs)

    monkeypatch.setattr("fused_engine.training.training_runner.create_splink_linker", _spy_create)
    ctx_em = _run_job(t_store, "j_tr_mk1", "train_em", {"kind": "em"})
    assert seen_val_flags == [False]
    assert seen_uid_cols == ["rec_id"]
    assert ctx_em.is_checkpoint_done("init", "0")

    seen_u_mps: list[int] = []

    def _spy_u(_lnk: Any, **kw: Any) -> None:
        seen_u_mps.append(int(kw["max_pairs"]))

    monkeypatch.setattr(tr_mod, "estimate_u_using_random_sampling", _spy_u)
    _run_job(t_store, "j_u_mp1", "train_u", {"kind": "".join(["u"]), "max_pairs": 123})
    _run_job(t_store, "j_u_mp2", "train_em", {"kind": "unsupervised", "max_pairs": 123})
    assert seen_u_mps == [123, 5_000_000]

    lnk_s = create_splink_linker(
        con,
        {"tr": "src_tr"},
        {"link_type": "dedupe_only", "comparisons": [_exact("fn")]},
        t_store.temp_dir,
        validate_settings=False,
    )
    tr_runner._save_trained_model(
        ctx_em,
        con,
        t_store,
        lnk_s,
        {"tr": "src_tr"},
        [],
        {
            "link_type": "dedupe_only",
            "blocking_rules_to_generate_predictions": ["l.fn = r.fn"],
            "comparisons": [_exact("fn")],
        },
        {},
        "em",
        42,
        {},
        tmp_path / "ckpt_s.json",
    )
    with t_store.get_sqlite_session() as s:
        mv_last = s.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc())).first()
        assert mv_last is not None
        assert mv_last.blocking_hash != "initial"


def test_training_runner_prior_stage_mutant_kills(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill surviving _run_prior_stage mutants in training_runner.py."""
    import fused_engine.training.training_runner as tr_runner

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_pr (rec_id INT, fn VARCHAR); INSERT INTO src_pr VALUES (1, 'Ada'), (2, 'Ada')")
    prior_calls: list[dict[str, Any]] = []

    def _spy_prior(**kw: Any) -> float:
        prior_calls.append(kw)
        return 0.05

    monkeypatch.setattr(splink_training, "estimate_probability_two_random_records_match", _spy_prior)
    ctx_p = JobContext("j_pr_mk", "train_prior", {}, t_store, threading.Event())
    with t_store.get_sqlite_session() as s:
        s.add(Job(id="j_pr_mk", kind="train_prior", status="running", params_json={}))
        s.commit()
    ckpt_p = tmp_path / "ckpt_p.json"
    saved_p: dict[str, Any] = {}
    tr_runner._run_prior_stage(
        ctx_p,
        con,
        {"tr": "src_pr"},
        {"deterministic_matching_rules": ["l.fn = r.fn"]},
        {},
        "".join(["u"]),
        "dedupe_only",
        "rec_id",
        42,
        saved_p,
        ckpt_p,
    )
    assert prior_calls == []
    tr_runner._run_prior_stage(
        ctx_p,
        con,
        {"tr": "src_pr"},
        {"deterministic_matching_rules": ["l.fn = r.fn"]},
        {},
        "x_em",
        "dedupe_only",
        "rec_id",
        42,
        {},
        ckpt_p,
    )
    assert len(prior_calls) == 1
    prior_calls.clear()
    tr_runner._run_prior_stage(
        ctx_p,
        con,
        {"tr": "src_pr"},
        {},
        {"recall": 0.9},
        "".join(["prior"]),
        "dedupe_only",
        "rec_id",
        42,
        saved_p,
        ckpt_p,
    )
    assert len(prior_calls) == 1
    assert prior_calls[0]["recall"] == pytest.approx(0.9)
    assert ckpt_p.is_file()
    prior_calls.clear()
    tr_runner._run_prior_stage(ctx_p, con, {"tr": "src_pr"}, {}, {}, "em", "dedupe_only", "rec_id", 42, {}, ckpt_p)
    assert prior_calls == []

    ctx_u_done = JobContext("j_u_done", "train_u", {}, t_store, threading.Event())
    with t_store.get_sqlite_session() as s:
        s.add(Job(id="j_u_done", kind="train_u", status="running", params_json={}))
        s.commit()
    ctx_u_done.record_checkpoint(step="prior", chunk_key="0", output_path="", row_count=0, duration_ms=0, status="done")
    tr_runner._run_prior_stage(
        ctx_u_done, con, {"tr": "src_pr"}, {}, {}, "u", "dedupe_only", "rec_id", 42, {}, tmp_path / "ckpt_u.json"
    )


def test_model_registry_and_param_diffs_mutant_kills(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving mutants in model_registry.py and param_diffs.py."""
    from types import SimpleNamespace

    from sqlalchemy import text

    import fused_engine.training.model_registry as mr_mod
    import fused_engine.training.param_diffs as pm_mod
    from fused_engine.storage.models import Meta

    assert mr_mod._version_dir_candidates("v1") == ["v1", "v0001"]
    cfg_box: dict[str, Any] = {"seed": 1}
    fake_store = SimpleNamespace(read_config=lambda: dict(cfg_box), write_config=lambda c: cfg_box.update(c))
    assert (
        mr_mod._update_store_active_model(fake_store, "v2", "bh2", has_target_pdir=True)["active_model_version"]  # type: ignore[arg-type]
        == "v2"
    )
    lvl_c: dict[str, Any] = {"m_probability": None, "u_probability": 0.0}
    mr_mod._clamp_level_probs(lvl_c)
    assert lvl_c["u_probability"] == 1e-6
    assert mr_mod._resolve_ckpt_dir(t_store) == t_store.cache_dir / "checkpoints"

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_mr (unique_id INT, fn VARCHAR); INSERT INTO src_mr VALUES (1, 'Ada'), (2, 'Ada')")
    assert mr_mod._model_blocking_hash(con, {"mr": "src_mr"}, rules=["l.fn = r.fn"]) != "initial"

    with t_store.get_sqlite_session() as s:
        mv1 = mr_mod.save_model_version(
            s, t_store, {"comparisons": [_exact("fn")]}, {"applied": True, "blocking_hash": "bh_mr"}
        )
        mv2 = mr_mod.save_model_version(
            s, t_store, {"comparisons": [_exact("fn")]}, {"applied": False, "blocking_hash": "bh_mr2"}
        )
        assert t_store.read_config().get("active_model_version") == mv1.version
        assert s.get(Meta, 1) is not None
        s.execute(text("UPDATE meta SET draft_config_json = '{\"ext_flag\": 9}' WHERE id = 1"))
        assert mr_mod._stage_active_model_config(s, t_store, mv2)["ext_flag"] == 9
        orig_commit = s.commit
        flaky = {"n": 0}

        def _flaky_commit() -> None:
            flaky["n"] += 1
            if flaky["n"] == 1:
                raise OperationalError("COMMIT", {}, Exception("database is locked"))
            orig_commit()

        monkeypatch.setattr(s, "commit", _flaky_commit)
        mr_mod._activate_target(s, t_store, mv2)
        assert flaky["n"] >= 2
        mr_mod._sync_activated_store(t_store, target=mv2)
        mr_mod._write_model_artifacts(t_store, mv2, {"comparisons": []}, s_ver="5.0.0")
        mr_mod._finish_job(JobContext("j_fin", "train_em", {}, t_store, threading.Event()), store=t_store)

    assert pm_mod._finite_prob(0.1234567891) == 0.123456789
    assert pm_mod._bayes_weight(0.9, 0.1) == 3.1699
    assert pm_mod._level_key_and_label({}, 1)[1] == "Level 2"
    diff = pm_mod.compute_model_parameter_diffs(
        {
            "probability_two_random_records_match": 0.123456789,
            "comparisons": [
                {
                    "output_column_name": "fn",
                    "comparison_levels": [
                        {
                            "sql_condition": "l.fn = r.fn",
                            "label_for_charts": "Exact",
                            "m_probability": 0.123456789,
                            "u_probability": 0.05,
                        }
                    ],
                }
            ],
        },
        {
            "probability_two_random_records_match": 0.234567891,
            "comparisons": [
                {
                    "output_column_name": "fn",
                    "comparison_levels": [{"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.5}],
                }
            ],
        },
    )
    assert diff["probability_two_random_records_match"]["right"] == 0.234567891
    assert diff["comparisons"][0]["levels"][0]["label"] == "Exact"
    diff_m = pm_mod.compute_model_parameter_diffs(
        {
            "comparisons": [
                {
                    "output_column_name": "fn",
                    "comparison_levels": [
                        {"sql_condition": "l.fn = r.fn", "m_probability": 0.111111111, "u_probability": 0.05}
                    ],
                }
            ]
        },
        {
            "comparisons": [
                {
                    "output_column_name": "fn",
                    "comparison_levels": [
                        {"sql_condition": "l.fn = r.fn", "m_probability": 0.222222229, "u_probability": 0.05}
                    ],
                }
            ]
        },
    )
    assert diff_m["comparisons"][0]["levels"][0]["m_delta"] == 0.111111118


def test_tf_and_holdout_benchmark_mutant_kills(
    t_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill surviving mutants in tf_and_rules.py and holdout_benchmark.py."""
    from types import SimpleNamespace

    import fused_engine.training.holdout_benchmark as hb_mod
    import fused_engine.training.model_registry as mr_mod
    import fused_engine.training.tf_and_rules as tf_mod
    from fused_engine.storage.models import ReviewRound

    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_mr (unique_id INT, fn VARCHAR); INSERT INTO src_mr VALUES (1, 'Ada'), (2, 'Ada')")
    assert tf_mod._table_avail_cols(con, ["src_mr"]) == {"unique_id", "fn"}
    assert tf_mod._linker_input_column_map(
        con,
        SimpleNamespace(
            _input_tables_dict={
                "a": SimpleNamespace(physical_name="src_mr"),
                "b": SimpleNamespace(physical_name="nonexistent_mr"),
            }
        ),
    ) == {"unique_id": "unique_id", "fn": "fn"}
    orig_lv = {"sql_condition": "l.fn = r.fn"}
    tf_mod._apply_tf_column_overrides([{"output_column_name": "fn", "comparison_levels": [orig_lv]}], ["fn"])
    assert "tf_adjustment" not in orig_lv

    monkeypatch.setattr(tr_mod, "materialize_tf_tables", _raiser(RuntimeError("tf fail")))
    lnk_tf = create_splink_linker(
        con,
        {"mr": "src_mr"},
        {"link_type": "dedupe_only", "comparisons": [_exact("fn")]},
        t_store.temp_dir,
        validate_settings=False,
    )
    assert (
        tf_mod._materialize_tf_tables(
            con,
            t_store,
            lnk_tf,
            {"mr": "src_mr"},
            {"comparisons": [_exact("fn")]},
            {"materialize_tf_tables": 0, "tf_adjustment_columns": ["fn"]},
        )
        == []
    )

    bad_dir = tmp_path / "bad_pqs"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "bad.tmp.parquet").write_bytes(b"bad")
    (bad_dir / "sub.parquet").mkdir(parents=True, exist_ok=True)
    assert hb_mod._valid_parquets_in_dir(bad_dir) == []
    assert hb_mod._resolve_stripped_seen_side("default", "zeta:1", {"zeta"}) == ("zeta", "1")
    assert hb_mod._fallback_cfg_source_count({"table": "t"}, "k", lambda _n: -1) is None

    bhash_ho = "bh_ho_disk"
    for sub, fn in (("blocked", "b1.parquet"), ("scored/v1", "s1.parquet")):
        p = t_store.pairs_dir / bhash_ho / sub
        p.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [1.0]}), p / fn)
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "mr"}],
            "blocking": ["l.fn = r.fn"],
            "active_blocking_hash": bhash_ho,
        }
    )
    with t_store.get_sqlite_session() as s:
        mv_d = mr_mod.save_model_version(
            s, t_store, {"comparisons": [_exact("fn")]}, {"applied": True, "blocking_hash": bhash_ho}
        )
        s.add_all(
            [LabelSet(id="ls_hb_g", name="Gold", kind="gold"), LabelSet(id="ls_hb_ho", name="HO", kind="holdout")]
        )
        s.flush()
        s.add(
            Label(
                id="l_hb_g",
                label_set_id="ls_hb_g",
                uid_l="1",
                uid_r="2",
                src_l="mr",
                src_r="mr",
                clerical_match_score=1.0,
                reviewer="qa",
                queue_source="al",
            )
        )
        s.add(
            ReviewRound(
                id="rr_hb_act",
                label_set_id="ls_hb_g",
                model_in_version=mv_d.version,
                status="active",
                record_ids_json=["mr:::3:::mr:::4"],
            )
        )
        s.commit()
        _, bf, sf = hb_mod.discover_holdout_pair_files(con, t_store, mv_d, {"active_blocking_hash": bhash_ho})
        assert len(bf) == 1
        assert len(sf) == 1
    seen_ho = hb_mod._collect_non_holdout_seen_pairs(t_store, "mr")
    assert ("mr", "1", "mr", "2") in seen_ho
    assert ("mr", "3", "mr", "4") in seen_ho

    seen_s_src: list[Any] = []
    monkeypatch.setattr(tr_mod, "discover_holdout_pair_files", lambda *_a: (bhash_ho, bf, sf))
    monkeypatch.setattr(
        tr_mod, "persist_holdout_sample_round", lambda _c, _s, **kw: seen_s_src.append(kw["scored_src"])
    )
    hb_mod.run_holdout_benchmark_job(
        JobContext("j_hb_sf", "holdout_benchmark", {"label_set_id": "ls_hb_ho"}, t_store, threading.Event())
    )
    assert seen_s_src == [sf]
