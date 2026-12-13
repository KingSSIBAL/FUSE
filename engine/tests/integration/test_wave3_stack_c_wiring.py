"""Integration tests for Wave 3 Stack C: Cleanlab retrain, Beta calibration, LTT presets, and monotonicity."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.deps import set_active_store
from fused_engine.app import create_app
from fused_engine.cluster.runner import resolve_ltt_threshold_preset, run_cluster_job
from fused_engine.errors import FuseProblemError
from fused_engine.predict import (
    annotate_parquet_with_beta_calibration,
    extract_beta_calibration_params,
    run_predict_job,
)
from fused_engine.review import apply_beta_calibration
from fused_engine.schemas import LttConfig
from fused_engine.storage.models import Job, Label, LabelSet, ModelVersion
from fused_engine.storage.store import ProjectStore
from fused_engine.training import run_retrain_round_job, run_training_job
from tests.integration.conftest import default_people_comparisons, run_job_sync

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

pytestmark = pytest.mark.integration

_AUTH_HEADERS: dict[str, str] = {"Authorization": "Bearer test-token", "Host": "127.0.0.1"}


def _seed_cleanlab_project(store: ProjectStore) -> None:
    rows: list[str] = []
    for idx in range(1, 15):
        a_id, b_id = idx * 2 - 1, idx * 2
        rows.append(f"({a_id}, 'First{idx}', 'Fam{idx}', '198{idx % 10}-01-01', 'City{idx}')")
        rows.append(f"({b_id}, 'First{idx}', 'Fam{idx}', '198{idx % 10}-01-01', 'City{idx}')")
    con = store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE norm_people (unique_id BIGINT, first_name VARCHAR, surname VARCHAR, dob VARCHAR, city VARCHAR); "
        f"INSERT INTO norm_people VALUES {', '.join(rows)};"
    )
    store.write_config(
        {
            **store.read_config(),
            "sources": [{"name": "people"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.surname = r.surname"],
            "comparisons": default_people_comparisons(("first_name", "surname", "dob", "city")),
            "seed": 42,
        }
    )


def _seed_noisy_label_set(store: ProjectStore, lsid: str) -> int:
    labels: list[Label] = []
    for idx in range(1, 13):
        labels.append(
            Label(
                id=f"lbl_pos_{idx}",
                label_set_id=lsid,
                uid_l=str(idx * 2 - 1),
                uid_r=str(idx * 2),
                src_l="people",
                src_r="people",
                clerical_match_score=1.0,
                reviewer="tester",
                queue_source="manual",
            )
        )
    for idx in range(1, 13):
        other = (idx % 12) + 1
        labels.append(
            Label(
                id=f"lbl_neg_{idx}",
                label_set_id=lsid,
                uid_l=str(idx * 2 - 1),
                uid_r=str(other * 2 - 1),
                src_l="people",
                src_r="people",
                clerical_match_score=0.0,
                reviewer="tester",
                queue_source="manual",
            )
        )
    # Two clear mislabels: identical duplicate labeled 0.0 and totally distinct pair labeled 1.0
    labels.extend(
        [
            Label(
                id="lbl_mis_fn",
                label_set_id=lsid,
                uid_l="25",
                uid_r="26",
                src_l="people",
                src_r="people",
                clerical_match_score=0.0,
                reviewer="tester",
                queue_source="manual",
            ),
            Label(
                id="lbl_mis_fp",
                label_set_id=lsid,
                uid_l="25",
                uid_r="27",
                src_l="people",
                src_r="people",
                clerical_match_score=1.0,
                reviewer="tester",
                queue_source="manual",
            ),
        ]
    )
    with store.get_sqlite_session() as sess:
        sess.add(LabelSet(id=lsid, name="NoisyLabels", kind="human"))
        sess.flush()
        sess.add_all(labels)
        sess.commit()
    return len(labels)


@pytest.fixture
async def api_client(
    trained_people_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[tuple[AsyncClient, ProjectStore], None]:
    monkeypatch.setenv("FUSED_TOKEN", "test-token")
    app = create_app()
    set_active_store(trained_people_store)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as ac:
            yield ac, trained_people_store
    finally:
        set_active_store(None)


def test_cleanlab_filtered_retrain_records_excluded_count_and_monotonicity(tmp_path: Path) -> None:
    with ProjectStore.open_project(tmp_path / "cleanlab_retrain") as store:
        _seed_cleanlab_project(store)
        run_job_sync(
            store,
            "train_em",
            {"kind": "em", "max_pairs": 2000, "seed": 42, "training_rule": "l.surname = r.surname"},
            run_training_job,
            job_id="j_em_cleanlab",
        )
        total_labels = _seed_noisy_label_set(store, "ls_noisy")

        run_job_sync(
            store,
            "train_retrain_round",
            {"kind": "retrain_round", "label_set_id": "ls_noisy", "exclude_suspected_mislabels": False, "seed": 42},
            run_retrain_round_job,
            job_id="j_retrain_raw",
        )
        run_job_sync(
            store,
            "train_retrain_round",
            {"kind": "retrain_round", "label_set_id": "ls_noisy", "exclude_suspected_mislabels": True, "seed": 42},
            run_retrain_round_job,
            job_id="j_retrain_clean",
        )

        with store.get_sqlite_session() as sess:
            models = list(sess.scalars(select(ModelVersion).order_by(ModelVersion.created_at.asc())).all())
            assert len(models) == 3
            mv_em, mv_raw, mv_clean = models
            assert "bayes_factor_monotonicity" in (mv_em.metrics_json or {})
            assert mv_raw.metrics_json["cleanlab_exclusion_enabled"] is False
            assert mv_raw.metrics_json["cleanlab_excluded_count"] == 0
            assert mv_raw.label_count == total_labels

            assert mv_clean.metrics_json["cleanlab_exclusion_enabled"] is True
            assert int(mv_clean.metrics_json["cleanlab_excluded_count"]) >= 1
            assert mv_clean.label_count == total_labels - int(mv_clean.metrics_json["cleanlab_excluded_count"])
            assert "bayes_factor_monotonicity" in mv_clean.metrics_json
            assert isinstance(mv_clean.metrics_json["bayes_factor_monotonicity"]["is_monotonic"], bool)


def test_cleanlab_retrain_raises_422_when_all_labels_excluded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with ProjectStore.open_project(tmp_path / "cleanlab_all_excluded") as store:
        _seed_cleanlab_project(store)
        run_job_sync(
            store,
            "train_em",
            {"kind": "em", "max_pairs": 2000, "seed": 42, "training_rule": "l.surname = r.surname"},
            run_training_job,
            job_id="j_em_all_excl",
        )
        _seed_noisy_label_set(store, "ls_all_excl")
        monkeypatch.setattr(
            "fused_engine.training.cleanlab_filter.detect_noisy_labels_confident_learning",
            lambda feats, _labels, **_kw: ([False] * len(feats), [0.01] * len(feats)),
        )
        with pytest.raises(FuseProblemError, match="filtered out all usable labels") as exc_info:
            run_job_sync(
                store,
                "train_retrain_round",
                {
                    "kind": "retrain_round",
                    "label_set_id": "ls_all_excl",
                    "exclude_suspected_mislabels": True,
                    "seed": 42,
                },
                run_retrain_round_job,
                job_id="j_retrain_all_excl",
            )
        assert exc_info.value.status_code == 422
        assert exc_info.value.code == "CLEANLAB_NO_USABLE_LABELS"


@pytest.mark.asyncio
async def test_training_router_forwards_exclude_suspected_mislabels(
    api_client: tuple[AsyncClient, ProjectStore],
) -> None:
    ac, store = api_client
    with store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_fwd", name="Fwd", kind="human"))
        sess.commit()

    resp = await ac.post(
        "/api/v1/training/run",
        headers=_AUTH_HEADERS,
        json={"kind": "retrain_round", "label_set_id": "ls_fwd", "exclude_suspected_mislabels": True},
    )
    assert resp.status_code == 202
    jid = resp.json()["job_id"]
    with store.get_sqlite_session() as sess:
        job = sess.get(Job, jid)
        assert job is not None
        assert (job.params_json or {}).get("exclude_suspected_mislabels") is True


@pytest.mark.asyncio
async def test_beta_calibration_wired_in_predict_preview_and_score_pair(
    api_client: tuple[AsyncClient, ProjectStore],
) -> None:
    ac, store = api_client
    a_val, b_val, c_val = 1.35, 0.85, -0.25
    with store.get_sqlite_session() as sess:
        mv = sess.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
        assert mv is not None
        ver = mv.version
        mv.metrics_json = {**(mv.metrics_json or {}), "beta_calibration": {"a": a_val, "b": b_val, "c": c_val}}
        flag_modified(mv, "metrics_json")
        sess.add(mv)
        sess.commit()

    run_job_sync(
        store,
        "score_full",
        {"model_version": ver, "mode": "full", "use_beta_calibration": True},
        run_predict_job,
        job_id="j_predict_beta",
    )
    scored_files = list(store.pairs_dir.glob("**/scored/**/*.parquet"))
    assert scored_files
    schema_names = pq.read_schema(scored_files[0]).names
    assert "calibrated_probability" in schema_names

    r_cal = await ac.get(
        "/api/v1/predict/pairs-preview",
        headers=_AUTH_HEADERS,
        params={"model_version": ver, "use_beta_calibration": "true"},
    )
    assert r_cal.status_code == 200
    rows_cal = r_cal.json()["rows"]
    assert len(rows_cal) > 0
    for row in rows_cal:
        expected = apply_beta_calibration([float(row["match_probability"])], a_val, b_val, c_val)[0]
        assert row["calibrated_probability"] == pytest.approx(expected, rel=1e-5, abs=1e-6)

    r_raw = await ac.get(
        "/api/v1/predict/pairs", headers=_AUTH_HEADERS, params={"model_version": ver, "use_beta_calibration": "false"}
    )
    assert r_raw.status_code == 200
    assert all(row["calibrated_probability"] is None for row in r_raw.json()["rows"])

    r_sp_cal = await ac.post(
        "/api/v1/predict/score-pair",
        headers=_AUTH_HEADERS,
        json={
            "uid_l": "1",
            "uid_r": "2",
            "src_l": "people_records",
            "src_r": "people_records",
            "use_beta_calibration": True,
        },
    )
    assert r_sp_cal.status_code == 200
    sp_cal = r_sp_cal.json()
    expected_sp = apply_beta_calibration([float(sp_cal["match_probability"])], a_val, b_val, c_val)[0]
    assert sp_cal["calibrated_probability"] == pytest.approx(expected_sp, rel=1e-5, abs=1e-6)

    r_sp_raw = await ac.post(
        "/api/v1/predict/score-pair",
        headers=_AUTH_HEADERS,
        json={
            "uid_l": "1",
            "uid_r": "2",
            "src_l": "people_records",
            "src_r": "people_records",
            "use_beta_calibration": False,
        },
    )
    assert r_sp_raw.status_code == 200
    assert r_sp_raw.json()["calibrated_probability"] is None


@pytest.mark.asyncio
async def test_ltt_cluster_presets_enforce_certification_and_apply_thresholds(
    api_client: tuple[AsyncClient, ProjectStore],
) -> None:
    ac, store = api_client
    with store.get_sqlite_session() as sess:
        mv = sess.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
        assert mv is not None
        ver = mv.version

    run_job_sync(store, "score_full", {"model_version": ver, "mode": "full"}, run_predict_job, job_id="j_predict_ltt")

    # Uncertified LTT must fail with 409 LTT_NOT_CERTIFIED both via HTTP and direct job runner
    r_409 = await ac.post(
        "/api/v1/predict/cluster",
        headers=_AUTH_HEADERS,
        json={"model_version": ver, "threshold_preset": "ltt_auto_accept"},
    )
    assert r_409.status_code == 409
    assert r_409.json()["code"] == "LTT_NOT_CERTIFIED"

    with pytest.raises(FuseProblemError, match="LTT thresholds") as exc_info:
        run_job_sync(
            store,
            "cluster",
            {"model_version": ver, "threshold_preset": "ltt_auto_reject"},
            run_cluster_job,
            job_id="j_cluster_uncert",
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "LTT_NOT_CERTIFIED"

    # Persist certified LTT thresholds and verify both presets
    tau_lo, tau_hi = 0.15, 0.85
    ltt_cfg = LttConfig(enabled=True, lower_threshold=tau_lo, upper_threshold=tau_hi, alpha=0.05).model_dump()
    store.write_config({**store.read_config(), "ltt": ltt_cfg})

    run_job_sync(
        store,
        "cluster",
        {"model_version": ver, "threshold_preset": "ltt_auto_accept"},
        run_cluster_job,
        job_id="j_cluster_acc",
    )
    with store.get_sqlite_session() as sess:
        mv_acc = sess.get(ModelVersion, ver)
        assert mv_acc is not None
        assert mv_acc.threshold_weight == pytest.approx(math.log2(tau_hi / (1.0 - tau_hi)), abs=1e-6)
        assert mv_acc.metrics_json["cluster_metrics"]["threshold_preset"] == "ltt_auto_accept"

    run_job_sync(
        store,
        "cluster",
        {"model_version": ver, "threshold_preset": "ltt_auto_reject"},
        run_cluster_job,
        job_id="j_cluster_rej",
    )
    with store.get_sqlite_session() as sess:
        mv_rej = sess.get(ModelVersion, ver)
        assert mv_rej is not None
        assert mv_rej.threshold_weight == pytest.approx(math.log2(tau_lo / (1.0 - tau_lo)), abs=1e-6)
        assert mv_rej.metrics_json["cluster_metrics"]["threshold_preset"] == "ltt_auto_reject"

    r_202 = await ac.post(
        "/api/v1/predict/cluster",
        headers=_AUTH_HEADERS,
        json={"model_version": ver, "threshold_preset": "ltt_auto_accept"},
    )
    assert r_202.status_code == 202


def test_bayes_factor_monotonicity_warnings_persisted_after_em_training(tmp_path: Path) -> None:
    inverted_comparison: dict[str, Any] = {
        "output_column_name": "first_name",
        "comparison_levels": [
            {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True},
            {
                "sql_condition": '"first_name_l" = "first_name_r"',
                "label_for_charts": "Exact match",
                "m_probability": 0.15,
                "u_probability": 0.10,
                "fix_m_probability": True,
                "fix_u_probability": True,
            },
            {
                "sql_condition": 'jaro_winkler_similarity("first_name_l", "first_name_r") >= 0.70',
                "label_for_charts": "Fuzzy match",
                "m_probability": 0.75,
                "u_probability": 0.05,
                "fix_m_probability": True,
                "fix_u_probability": True,
            },
            {
                "sql_condition": "ELSE",
                "m_probability": 0.10,
                "u_probability": 0.85,
                "fix_m_probability": True,
                "fix_u_probability": True,
            },
        ],
    }
    with ProjectStore.open_project(tmp_path / "bf_mono_em") as store:
        _seed_cleanlab_project(store)
        cfg = store.read_config()
        cfg["comparisons"] = [inverted_comparison, *default_people_comparisons(("surname", "dob"))]
        store.write_config(cfg)

        run_job_sync(
            store,
            "train_em",
            {"kind": "em", "max_pairs": 1000, "seed": 42, "training_rule": "l.surname = r.surname"},
            run_training_job,
            job_id="j_em_inverted",
        )
        with store.get_sqlite_session() as sess:
            mv = sess.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
            assert mv is not None
            diag = (mv.metrics_json or {}).get("bayes_factor_monotonicity")
            assert isinstance(diag, dict)
            assert diag["is_monotonic"] is False
            assert diag["warning_count"] >= 1
            fn_warns = [w for w in diag["warnings"] if w["comparison"] == "first_name"]
            assert len(fn_warns) == 1
            assert fn_warns[0]["higher_level_label"] == "Exact match"
            assert fn_warns[0]["lower_level_label"] == "Fuzzy match"
            assert fn_warns[0]["lower_log2_bf"] > fn_warns[0]["higher_log2_bf"]


def test_cleanlab_small_label_set_flags_zero_and_succeeds(tmp_path: Path) -> None:
    with ProjectStore.open_project(tmp_path / "cleanlab_tiny") as store:
        _seed_cleanlab_project(store)
        run_job_sync(
            store,
            "train_em",
            {"kind": "em", "max_pairs": 1000, "seed": 42, "training_rule": "l.surname = r.surname"},
            run_training_job,
            job_id="j_em_tiny",
        )
        with store.get_sqlite_session() as sess:
            sess.add(LabelSet(id="ls_tiny", name="Tiny", kind="human"))
            sess.flush()
            sess.add_all(
                [
                    Label(
                        id="lt_1",
                        label_set_id="ls_tiny",
                        uid_l="1",
                        uid_r="2",
                        src_l="people",
                        src_r="people",
                        clerical_match_score=1.0,
                        reviewer="t",
                        queue_source="manual",
                    ),
                    Label(
                        id="lt_2",
                        label_set_id="ls_tiny",
                        uid_l="1",
                        uid_r="3",
                        src_l="people",
                        src_r="people",
                        clerical_match_score=0.0,
                        reviewer="t",
                        queue_source="manual",
                    ),
                ]
            )
            sess.commit()
        run_job_sync(
            store,
            "train_retrain_round",
            {"kind": "retrain_round", "label_set_id": "ls_tiny", "exclude_suspected_mislabels": True, "seed": 42},
            run_retrain_round_job,
            job_id="j_retrain_tiny",
        )
        with store.get_sqlite_session() as sess:
            mv = sess.scalar(select(ModelVersion).where(ModelVersion.kind == "labels"))
            assert mv is not None
            assert mv.metrics_json["cleanlab_exclusion_enabled"] is True
            assert mv.metrics_json["cleanlab_excluded_count"] == 0
            assert mv.label_count == 2


@pytest.mark.asyncio
async def test_beta_calibration_on_demand_preview_and_error_edges(
    api_client: tuple[AsyncClient, ProjectStore], tmp_path: Path
) -> None:
    ac, store = api_client
    a_val, b_val, c_val = 1.2, 0.9, -0.1
    with store.get_sqlite_session() as sess:
        mv = sess.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
        assert mv is not None
        ver = mv.version
        mv.metrics_json = {**(mv.metrics_json or {}), "beta_calibration": {"a": a_val, "b": b_val, "c": c_val}}
        flag_modified(mv, "metrics_json")
        sess.add(mv)
        sess.commit()

    # Score WITHOUT use_beta_calibration so preview must compute calibrated_probability on demand
    run_job_sync(
        store,
        "score_full",
        {"model_version": ver, "mode": "full", "use_beta_calibration": False},
        run_predict_job,
        job_id="j_predict_ondemand",
    )
    r_prev = await ac.get(
        "/api/v1/predict/pairs", headers=_AUTH_HEADERS, params={"model_version": ver, "use_beta_calibration": "true"}
    )
    assert r_prev.status_code == 200
    rows = r_prev.json()["rows"]
    assert rows
    for row in rows:
        expected = apply_beta_calibration([float(row["match_probability"])], a_val, b_val, c_val)[0]
        assert row["calibrated_probability"] == pytest.approx(expected, rel=1e-5, abs=1e-6)

    r_missing = await ac.post(
        "/api/v1/predict/score-pair",
        headers=_AUTH_HEADERS,
        json={"uid_l": "99999", "uid_r": "2", "src_l": "people_records", "src_r": "people_records"},
    )
    assert r_missing.status_code == 404
    assert r_missing.json()["code"] == "RECORD_NOT_FOUND"

    # Parameter validation and match_weight-only parquet fallback
    assert extract_beta_calibration_params(None) is None
    dummy_bad = ModelVersion(version="vx", kind="em", settings_json={}, metrics_json={"beta_calibration": "bad"})
    assert extract_beta_calibration_params(dummy_bad) is None
    dummy_nan = ModelVersion(
        version="vy",
        kind="em",
        settings_json={},
        metrics_json={"beta_calibration": {"a": 1.0, "b": float("nan"), "c": 0.0}},
    )
    assert extract_beta_calibration_params(dummy_nan) is None
    dummy_bool = ModelVersion(
        version="vz", kind="em", settings_json={}, metrics_json={"beta_calibration": {"a": True, "b": 1.0, "c": 0.0}}
    )
    assert extract_beta_calibration_params(dummy_bool) is None

    mw_pq = tmp_path / "mw_only.parquet"
    pq.write_table(pa.table({"unique_id_l": [1, 3], "unique_id_r": [2, 4], "match_weight": [2.0, float("nan")]}), mw_pq)
    con = store.get_duckdb_connection()
    annotate_parquet_with_beta_calibration(con, mw_pq, (a_val, b_val, c_val))
    annotate_parquet_with_beta_calibration(con, tmp_path / "does_not_exist.parquet", (a_val, b_val, c_val))
    out_tbl = pq.read_table(mw_pq)
    assert "calibrated_probability" in out_tbl.schema.names
    expected_mw_cal = apply_beta_calibration([1.0 / (1.0 + 2.0**-2.0)], a_val, b_val, c_val)[0]
    expected_nan_cal = apply_beta_calibration([0.5], a_val, b_val, c_val)[0]
    assert float(out_tbl["calibrated_probability"][0].as_py()) == pytest.approx(expected_mw_cal, rel=1e-5, abs=1e-6)
    nan_cal = float(out_tbl["calibrated_probability"][1].as_py())
    assert math.isfinite(nan_cal)
    assert nan_cal == pytest.approx(expected_nan_cal, rel=1e-5, abs=1e-6)


def test_ltt_preset_resolution_edges() -> None:
    assert resolve_ltt_threshold_preset({}, None) is None
    assert resolve_ltt_threshold_preset({}, "default") is None
    assert resolve_ltt_threshold_preset(
        {"ltt": {"certified": True, "tau_hi": 0.9, "tau_lo": 0.1}}, "ltt_auto_accept"
    ) == pytest.approx(math.log2(0.9 / 0.1), abs=1e-6)
    with pytest.raises(FuseProblemError, match="Unsupported threshold_preset") as bad_exc:
        resolve_ltt_threshold_preset({}, "unknown_preset")
    assert bad_exc.value.status_code == 400
    for bad_cfg in (
        {"ltt": {"certified": True, "enabled": False, "tau_hi": 0.9}},
        {"ltt": {"enabled": True, "upper_threshold": float("nan")}},
        {"ltt": {"enabled": True, "upper_threshold": True}},
    ):
        with pytest.raises(FuseProblemError, match="certified LTT") as exc:
            resolve_ltt_threshold_preset(bad_cfg, "ltt_auto_accept")
        assert exc.value.status_code == 409
        assert exc.value.code == "LTT_NOT_CERTIFIED"


@pytest.mark.asyncio
async def test_beta_refit_overrides_stale_preannotated_parquet_in_pairs_preview(
    api_client: tuple[AsyncClient, ProjectStore],
) -> None:
    ac, store = api_client
    with store.get_sqlite_session() as sess:
        mv = sess.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
        assert mv is not None
        ver = mv.version
        mv.metrics_json = {**(mv.metrics_json or {}), "beta_calibration": {"a": 1.1, "b": 0.9, "c": -0.2}}
        flag_modified(mv, "metrics_json")
        sess.add(mv)
        sess.commit()

    run_job_sync(
        store,
        "score_full",
        {"model_version": ver, "mode": "full", "use_beta_calibration": True},
        run_predict_job,
        job_id="j_predict_refit_beta",
    )

    # Refit Beta calibration parameters on the SAME model version without re-running predict
    a2, b2, c2 = 2.1, 0.4, 0.75
    with store.get_sqlite_session() as sess:
        mv_refit = sess.get(ModelVersion, ver)
        assert mv_refit is not None
        mv_refit.metrics_json = {**(mv_refit.metrics_json or {}), "beta_calibration": {"a": a2, "b": b2, "c": c2}}
        flag_modified(mv_refit, "metrics_json")
        sess.add(mv_refit)
        sess.commit()

    r_prev = await ac.get(
        "/api/v1/predict/pairs", headers=_AUTH_HEADERS, params={"model_version": ver, "use_beta_calibration": "true"}
    )
    assert r_prev.status_code == 200
    rows = r_prev.json()["rows"]
    assert rows
    for row in rows:
        expected_v2 = apply_beta_calibration([float(row["match_probability"])], a2, b2, c2)[0]
        assert row["calibrated_probability"] == pytest.approx(expected_v2, rel=1e-5, abs=1e-6)


def test_cleanlab_handles_missing_gamma_row_and_pipe_composite_uids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with ProjectStore.open_project(tmp_path / "cleanlab_pipe_and_dims") as store:
        con = store.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_pipe (unique_id VARCHAR, first_name VARCHAR, surname VARCHAR); "
            "INSERT INTO norm_pipe VALUES "
            "('a|1', 'Alice', 'Smith'), ('a|2', 'Alice', 'Smith'), "
            "('b|1', 'Bob', 'Jones'), ('b|2', 'Bob', 'Jones'), "
            "('c|1', 'Cara', 'Lee'), ('c|2', 'Cara', 'Lee');"
        )
        store.write_config(
            {
                **store.read_config(),
                "sources": [{"name": "pipe"}],
                "link_mode": "dedupe_only",
                "blocking": ["l.surname = r.surname"],
                "comparisons": default_people_comparisons(("first_name", "surname")),
                "seed": 42,
            }
        )
        run_job_sync(
            store,
            "train_em",
            {"kind": "em", "max_pairs": 1000, "seed": 42, "training_rule": "l.surname = r.surname"},
            run_training_job,
            job_id="j_em_pipe",
        )
        with store.get_sqlite_session() as sess:
            sess.add(LabelSet(id="ls_pipe", name="PipeLabels", kind="human"))
            sess.flush()
            sess.add_all(
                [
                    Label(
                        id="lp1",
                        label_set_id="ls_pipe",
                        uid_l="a|1",
                        uid_r="a|2",
                        src_l="pipe",
                        src_r="pipe",
                        clerical_match_score=1.0,
                        reviewer="t",
                        queue_source="manual",
                    ),
                    Label(
                        id="lp2",
                        label_set_id="ls_pipe",
                        uid_l="b|1",
                        uid_r="b|2",
                        src_l="pipe",
                        src_r="pipe",
                        clerical_match_score=1.0,
                        reviewer="t",
                        queue_source="manual",
                    ),
                    Label(
                        id="lp3",
                        label_set_id="ls_pipe",
                        uid_l="a|1",
                        uid_r="b|1",
                        src_l="pipe",
                        src_r="pipe",
                        clerical_match_score=0.0,
                        reviewer="t",
                        queue_source="manual",
                    ),
                    Label(
                        id="lp4",
                        label_set_id="ls_pipe",
                        uid_l="c|1",
                        uid_r="c|2",
                        src_l="pipe",
                        src_r="pipe",
                        clerical_match_score=0.0,
                        reviewer="t",
                        queue_source="manual",
                    ),
                ]
            )
            sess.commit()

        # Simulate one pair failing wide scoring ({}) while others return gamma_* vectors
        monkeypatch.setattr(
            "fused_engine.training.cleanlab_filter.score_pairs_wide",
            lambda _con, _s, _td, pairs, **_kw: [
                {} if i == 0 else {"gamma_first_name": 1.0, "gamma_surname": 1.0, "match_weight": 5.0}
                for i in range(len(pairs))
            ],
        )
        seen_dims: list[int] = []

        def _fake_cl(feats: list[tuple[float, ...]], _labels: list[int], **_kw: Any) -> tuple[list[bool], list[float]]:
            seen_dims.extend(len(row) for row in feats)
            # Exclude only the last pair ('c|1', 'c|2') which contains '|' in both UIDs
            return [True, True, True, False], [0.9, 0.9, 0.9, 0.05]

        monkeypatch.setattr("fused_engine.training.cleanlab_filter.detect_noisy_labels_confident_learning", _fake_cl)

        run_job_sync(
            store,
            "train_retrain_round",
            {"kind": "retrain_round", "label_set_id": "ls_pipe", "exclude_suspected_mislabels": True, "seed": 42},
            run_retrain_round_job,
            job_id="j_retrain_pipe",
        )
        assert seen_dims == [2, 2, 2, 2]
        with store.get_sqlite_session() as sess:
            mv = sess.scalar(select(ModelVersion).where(ModelVersion.kind == "labels"))
            assert mv is not None
            assert mv.metrics_json["cleanlab_excluded_count"] == 1
            assert mv.label_count == 3
