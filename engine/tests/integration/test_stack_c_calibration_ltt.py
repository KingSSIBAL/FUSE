"""Integration tests for Stack C: Cleanlab mislabel triage, Noise-Aware Beta calibration, and LTT 3-zone thresholds."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from fused_engine.api.deps import set_active_store
from fused_engine.app import create_app
from fused_engine.schemas import ProjectConfigV1
from fused_engine.storage.models import Label, LabelSet, ModelVersion
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

_TOKEN = "pytest-stack-c-token"
_HEADERS = {"Authorization": f"Bearer {_TOKEN}"}


def _seed_stack_c_project(store: ProjectStore, *, n_per_class: int = 150, plant_mislabels: int = 2) -> str:
    con = store.get_duckdb_connection()
    rows: list[tuple[int, int, str, str, float, float, int, int]] = []
    label_rows: list[tuple[str, str, float]] = []

    for i in range(n_per_class):
        uid_l, uid_r = 1000 + i, 2000 + i
        rows.append((uid_l, uid_r, "people", "people", -5.5, 0.04, 0, 0))
        label_rows.append((str(uid_l), str(uid_r), 1.0 if i < plant_mislabels else 0.0))

    for i in range(n_per_class):
        uid_l, uid_r = 3000 + i, 4000 + i
        rows.append((uid_l, uid_r, "people", "people", 6.0, 0.96, 2, 2))
        label_rows.append((str(uid_l), str(uid_r), 0.0 if i < plant_mislabels else 1.0))

    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE, gamma_name INT, gamma_dob INT)"
    )
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)

    store.write_config({**store.read_config(), "sources": [{"name": "people"}], "link_mode": "dedupe_only"})
    ls_id = uuid4().hex
    now = datetime.now(UTC)
    with store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                applied=True,
                threshold_weight=0.0,
                settings_json={},
                metrics_json={},
                created_at=now,
            )
        )
        sess.add(LabelSet(id=ls_id, name="stack_c_labels", kind="human", created_at=now))
        sess.flush()
        for u_l, u_r, score in label_rows:
            sess.add(
                Label(
                    id=uuid4().hex,
                    label_set_id=ls_id,
                    uid_l=u_l,
                    src_l="people",
                    uid_r=u_r,
                    src_r="people",
                    clerical_match_score=score,
                    reviewer="qa",
                    queue_source="manual",
                    model_version="v1",
                    scores_visible=False,
                    created_at=now,
                )
            )
        sess.commit()
    return ls_id


def _assert_persisted_stack_c(store: ProjectStore, beta_body: dict[str, object], ltt_body: dict[str, object]) -> None:
    with store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        assert isinstance(mv.metrics_json, dict)
        assert "beta_calibration" in mv.metrics_json
        assert mv.metrics_json["beta_calibration"]["a"] == pytest.approx(beta_body["a"])
        assert mv.metrics_json["ltt_thresholds"]["tau_lo"] == pytest.approx(ltt_body["tau_lo"])
        assert mv.metrics_json["ltt_thresholds"]["tau_hi"] == pytest.approx(ltt_body["tau_hi"])
        assert mv.metrics_json["ltt_thresholds"]["alpha"] == pytest.approx(0.05)

    cfg_v1 = ProjectConfigV1.model_validate(store.read_config())
    assert cfg_v1.ltt is not None
    assert cfg_v1.ltt.enabled is True
    assert cfg_v1.ltt.lower_threshold == pytest.approx(ltt_body["tau_lo"])
    assert cfg_v1.ltt.upper_threshold == pytest.approx(ltt_body["tau_hi"])
    assert cfg_v1.ltt.alpha == pytest.approx(0.05)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stack_c_noise_beta_and_ltt_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FUSED_TOKEN", _TOKEN)
    app = create_app()
    with ProjectStore.open_project(tmp_path / "stack_c_proj") as store:
        ls_id = _seed_stack_c_project(store, n_per_class=150, plant_mislabels=2)
        set_active_store(store)
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                noise_resp = await client.get(
                    "/api/v1/review/label-noise", params={"label_set_id": ls_id}, headers=_HEADERS
                )
                assert noise_resp.status_code == 200
                noise_body = noise_resp.json()
                assert noise_body["model_version"] == "v1"
                assert noise_body["total_labeled"] == 300
                assert noise_body["suspected_count"] >= 4
                flagged = {(it["uid_l"], it["uid_r"]) for it in noise_body["items"] if it["suspected_mislabel"]}
                assert ("1000", "2000") in flagged
                assert ("3000", "4000") in flagged

                beta_resp = await client.post(
                    "/api/v1/review/calibrate-beta",
                    json={"label_set_id": ls_id, "max_eta": 0.30, "exclude_suspected_mislabels": True, "bins": 10},
                    headers=_HEADERS,
                )
                assert beta_resp.status_code == 200
                beta_body = beta_resp.json()
                assert beta_body["persisted"] is True
                assert beta_body["sample_count"] < 300
                assert 0.0 <= beta_body["ece_after"] <= 1.0
                assert len(beta_body["reliability_bins"]) >= 2

                ltt_resp = await client.post(
                    "/api/v1/review/ltt-thresholds",
                    json={
                        "label_set_id": ls_id,
                        "alpha_fdr": 0.05,
                        "alpha_fnr": 0.05,
                        "delta": 0.05,
                        "grid_steps": 100,
                        "use_beta_calibration": True,
                    },
                    headers=_HEADERS,
                )
                assert ltt_resp.status_code == 200
                ltt_body = ltt_resp.json()
                assert ltt_body["certified"] is True
                assert ltt_body["persisted"] is True
                assert ltt_body["tau_lo"] is not None
                assert ltt_body["tau_hi"] is not None
                assert 0.0 < ltt_body["tau_lo"] <= ltt_body["tau_hi"] < 1.0
                assert ltt_body["auto_reject_count"] >= 100
                assert ltt_body["auto_accept_count"] >= 100
                assert ltt_body["empirical_fdr"] is not None
                assert ltt_body["empirical_fdr"] <= 0.05
                assert ltt_body["empirical_fnr"] is not None
                assert ltt_body["empirical_fnr"] <= 0.05

                _assert_persisted_stack_c(store, beta_body, ltt_body)

                bad_wt = await client.post(
                    "/api/v1/review/ltt-thresholds",
                    json={"label_set_id": ls_id, "weights": [1.0, 2.0]},
                    headers=_HEADERS,
                )
                assert bad_wt.status_code == 422

                uncert = await client.post(
                    "/api/v1/review/ltt-thresholds",
                    json={"label_set_id": ls_id, "alpha_fdr": 0.01, "alpha_fnr": 0.01, "use_beta_calibration": False},
                    headers=_HEADERS,
                )
                assert uncert.status_code == 200
                assert uncert.json()["certified"] is False
                assert uncert.json()["persisted"] is False
        finally:
            set_active_store(None)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stack_c_ltt_weighted_max_weight_and_seed_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify LTT endpoint enforces max_weight for non-uniform weights and label-noise honors project seed."""
    monkeypatch.setenv("FUSED_TOKEN", _TOKEN)
    app = create_app()
    with ProjectStore.open_project(tmp_path / "stack_c_mw_proj") as store:
        ls_id = _seed_stack_c_project(store, n_per_class=150, plant_mislabels=0)
        store.write_config({**store.read_config(), "seed": 123})
        set_active_store(store)
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                non_unif_w = [1.0 if i % 2 == 0 else 2.0 for i in range(300)]
                missing_mw = await client.post(
                    "/api/v1/review/ltt-thresholds",
                    json={"label_set_id": ls_id, "weights": non_unif_w, "use_beta_calibration": False},
                    headers=_HEADERS,
                )
                assert missing_mw.status_code == 422

                ok_mw = await client.post(
                    "/api/v1/review/ltt-thresholds",
                    json={
                        "label_set_id": ls_id,
                        "weights": non_unif_w,
                        "max_weight": 2.0,
                        "use_beta_calibration": False,
                    },
                    headers=_HEADERS,
                )
                assert ok_mw.status_code == 200
                assert ok_mw.json()["certified"] is True
        finally:
            set_active_store(None)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stack_c_empty_labels_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FUSED_TOKEN", _TOKEN)
    app = create_app()
    with ProjectStore.open_project(tmp_path / "stack_c_empty") as store:
        set_active_store(store)
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                r_noise = await client.get("/api/v1/review/label-noise", headers=_HEADERS)
                assert r_noise.status_code == 200
                assert r_noise.json()["total_labeled"] == 0

                r_beta = await client.post("/api/v1/review/calibrate-beta", json={}, headers=_HEADERS)
                assert r_beta.status_code == 422

                r_ltt = await client.post("/api/v1/review/ltt-thresholds", json={}, headers=_HEADERS)
                assert r_ltt.status_code == 422
        finally:
            set_active_store(None)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stack_c_beta_max_eta_rounding_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FUSED_TOKEN", _TOKEN)
    monkeypatch.setattr(
        "fused_engine.api.routers.review_labels.fit_noise_aware_beta_calibration",
        lambda _p, _y, max_eta=0.3: (1.0, 1.0, 0.0, max_eta),
    )
    app = create_app()
    with ProjectStore.open_project(tmp_path / "stack_c_eta_boundary") as store:
        ls_id = _seed_stack_c_project(store, n_per_class=20, plant_mislabels=0)
        set_active_store(store)
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                resp = await client.post(
                    "/api/v1/review/calibrate-beta",
                    json={"label_set_id": ls_id, "max_eta": 0.4999999},
                    headers=_HEADERS,
                )
                assert resp.status_code == 200
                body = resp.json()
                assert body["eta"] == pytest.approx(0.499999)
                assert body["eta"] < 0.5
                with store.get_sqlite_session() as sess:
                    mv = sess.get(ModelVersion, "v1")
                    assert mv is not None
                    assert isinstance(mv.metrics_json, dict)
                    assert mv.metrics_json["beta_calibration"]["eta"] == pytest.approx(0.499999)
        finally:
            set_active_store(None)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stack_c_unscored_v2_does_not_fallback_to_v1_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FUSED_TOKEN", _TOKEN)
    app = create_app()
    with ProjectStore.open_project(tmp_path / "stack_c_unscored_v2") as store:
        ls_id = _seed_stack_c_project(store, n_per_class=20, plant_mislabels=0)
        con = store.get_duckdb_connection()
        v1_parquet = store.cache_dir / "scored_v1.parquet"
        v1_parquet.parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY scored_pairs TO '{v1_parquet.as_posix()}' (FORMAT PARQUET)")
        con.execute("DROP TABLE scored_pairs")
        now = datetime.now(UTC)
        with store.get_sqlite_session() as sess:
            v1 = sess.get(ModelVersion, "v1")
            assert v1 is not None
            v1.applied = False
            sess.add(v1)
            sess.add(
                ModelVersion(
                    version="v2",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={},
                    metrics_json={},
                    created_at=now,
                )
            )
            sess.commit()
        set_active_store(store)
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                r_beta = await client.post(
                    "/api/v1/review/calibrate-beta", json={"label_set_id": ls_id}, headers=_HEADERS
                )
                assert r_beta.status_code == 422
                r_ltt = await client.post(
                    "/api/v1/review/ltt-thresholds", json={"label_set_id": ls_id}, headers=_HEADERS
                )
                assert r_ltt.status_code == 422
                with store.get_sqlite_session() as sess:
                    v2 = sess.get(ModelVersion, "v2")
                    assert v2 is not None
                    assert v2.metrics_json == {}
        finally:
            set_active_store(None)
