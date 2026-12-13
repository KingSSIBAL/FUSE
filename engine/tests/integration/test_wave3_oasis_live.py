"""Wave 3 Stack B integration tests: live OASIS propensity sampling, non-zero sample_size, LTT clerical filter, and retrain flag."""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import pytest
import splink.comparison_library as cl

from fused_engine.api.deps import set_active_store
from fused_engine.predict import run_predict_job
from fused_engine.review import compute_oasis_f1_propensities_duckdb
from fused_engine.schemas.review_outputs import OasisActiveInferenceMetrics
from fused_engine.storage.models import Job
from fused_engine.storage.store import ProjectStore, find_pool_parquets
from fused_engine.training import run_training_job

from .conftest import run_job_sync

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient


def _build_oasis_live_store(tmp_path: Path) -> ProjectStore:
    store = ProjectStore.open_project(tmp_path / "wave3_oasis_proj", project_name="Wave 3 OASIS Live")
    rows = [
        (1, "John", "Smith", "1980-01-01", "London"),
        (2, "John", "Smith", "1980-01-01", "York"),
        (3, "Jon", "Smith", "1980-01-01", "London"),
        (4, "Jon", "Smith", "1981-02-02", "London"),
        (5, "Joan", "Smith", "1980-01-01", "Bristol"),
        (6, "Jane", "Doe", "1990-05-15", "Bristol"),
        (7, "Jane", "Doe", "1990-05-15", "Leeds"),
        (8, "Janet", "Doe", "1990-05-15", "Bristol"),
        (9, "Janet", "Doe", "1991-06-16", "Bristol"),
        (10, "June", "Doe", "1990-05-15", "York"),
        (11, "Robert", "Taylor", "1975-11-20", "London"),
        (12, "Rob", "Taylor", "1975-11-20", "London"),
        (13, "Roberto", "Taylor", "1975-11-20", "York"),
        (14, "Bob", "Taylor", "1976-04-04", "London"),
        (15, "Alice", "Brown", "1988-03-10", "Oxford"),
        (16, "Alicia", "Brown", "1988-03-10", "Oxford"),
        (17, "Alex", "Brown", "1988-03-10", "Bath"),
        (18, "Alan", "Brown", "1995-07-25", "Oxford"),
    ]
    con = store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE norm_people (unique_id BIGINT, first_name VARCHAR, surname VARCHAR, dob VARCHAR, city VARCHAR)"
    )
    con.executemany("INSERT INTO norm_people VALUES (?, ?, ?, ?, ?)", rows)
    comps = [
        cast(
            "dict[str, Any]",
            cast("Any", cl.LevenshteinAtThresholds("first_name", [1, 2]).get_comparison("duckdb")).as_dict(),
        ),
        cast("dict[str, Any]", cast("Any", cl.ExactMatch("dob").get_comparison("duckdb")).as_dict()),
        cast("dict[str, Any]", cast("Any", cl.ExactMatch("city").get_comparison("duckdb")).as_dict()),
    ]
    store.write_config(
        {
            **store.read_config(),
            "seed": 42,
            "link_mode": "dedupe_only",
            "sources": [
                {
                    "name": "people",
                    "raw_table": "norm_people",
                    "norm_table": "norm_people",
                    "unique_id_col": "unique_id",
                }
            ],
            "blocking": ["l.surname = r.surname"],
            "comparisons": comps,
        }
    )
    run_job_sync(
        store,
        "train_em",
        {"kind": "em", "max_pairs": 1000, "seed": 42, "training_rule": "l.surname = r.surname"},
        run_training_job,
        job_id="j_w3_em",
    )
    mv = store.get_active_or_latest_model()
    assert mv is not None
    run_job_sync(
        store,
        "predict",
        {"model_version": mv.version, "threshold_match_weight": -10.0, "seed": 42},
        run_predict_job,
        job_id="j_w3_pred",
    )
    assert find_pool_parquets(store, mv.version, fallback_any=False)
    return store


def _pool_pair_probabilities(store: ProjectStore, model_ver: str) -> dict[tuple[str, str], float]:
    pool_files = [str(p) for p in find_pool_parquets(store, model_ver, fallback_any=False)]
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        rows = con.execute(
            "SELECT CAST(unique_id_l AS VARCHAR), CAST(unique_id_r AS VARCHAR), CAST(match_probability AS DOUBLE) "
            "FROM read_parquet(?, union_by_name=true)",
            [pool_files],
        ).fetchall()
    out: dict[tuple[str, str], float] = {}
    for ul, ur, p in rows:
        a, b = (str(ul), str(ur)) if str(ul) <= str(ur) else (str(ur), str(ul))
        out[(a, b)] = float(p)
    return out


def _parse_pair_endpoints(pair_id: str) -> tuple[str, str]:
    parts = pair_id.split(":")
    a, b = (parts[1], parts[3]) if len(parts) == 4 else (parts[0], parts[1])
    return (a, b) if a <= b else (b, a)


async def _verify_oasis_sampling_and_labels(
    client: AsyncClient, store: ProjectStore, ls_id: str, pool_size: int
) -> str:
    with patch(
        "fused_engine.api.routers.review_rounds.sampling.compute_oasis_f1_propensities_duckdb",
        wraps=compute_oasis_f1_propensities_duckdb,
    ) as oasis_spy:
        r1 = await client.post(
            "/api/v1/review/rounds", json={"label_set_id": ls_id, "sample_size": 4, "sampling_strategy": "oasis"}
        )
    assert r1.status_code == 200, r1.text
    assert oasis_spy.call_count >= 1
    rr1 = r1.json()
    assert len(rr1["record_ids"]) == 4
    assert (store.project_dir / "review" / f"round_{rr1['id']}_candidates.parquet").is_file()
    m1 = OasisActiveInferenceMetrics.model_validate(rr1["oasis_metrics"])
    assert m1.sample_size == 0
    assert m1.population_size == pool_size

    for idx, pair_id in enumerate(rr1["record_ids"]):
        uid_l, uid_r = _parse_pair_endpoints(str(pair_id))
        score = None if idx == 3 else (1.0 if idx < 2 else 0.0)
        lbl_res = await client.post(
            "/api/v1/review/labels",
            json={
                "label_set_id": ls_id,
                "round_id": rr1["id"],
                "uid_l": uid_l,
                "src_l": "people",
                "uid_r": uid_r,
                "src_r": "people",
                "clerical_match_score": score,
                "queue_source": "uncertain",
            },
        )
        assert lbl_res.status_code == 200, lbl_res.text

    list_res = await client.get("/api/v1/review/rounds", params={"label_set_id": ls_id})
    assert list_res.status_code == 200, list_res.text
    m_listed = OasisActiveInferenceMetrics.model_validate(list_res.json()[0]["oasis_metrics"])
    assert m_listed.sample_size == 3
    assert m_listed.population_size == pool_size
    assert all(math.isfinite(v) for v in (m_listed.precision, m_listed.recall, m_listed.f1))

    r2 = await client.post(
        "/api/v1/review/rounds", json={"label_set_id": ls_id, "sample_size": 2, "sampling_strategy": "oasis"}
    )
    assert r2.status_code == 200, r2.text
    assert OasisActiveInferenceMetrics.model_validate(r2.json()["oasis_metrics"]).sample_size == 3
    return str(rr1["id"])


async def _verify_ltt_clerical_filter(
    client: AsyncClient, store: ProjectStore, pair_probs: dict[tuple[str, str], float]
) -> None:
    distinct_probs = sorted(set(pair_probs.values()))
    assert len(distinct_probs) >= 3
    tau_lo = (distinct_probs[0] + distinct_probs[1]) / 2.0
    tau_hi = (distinct_probs[-2] + distinct_probs[-1]) / 2.0
    cfg = store.read_config()
    cfg["ltt"] = {"enabled": True, "lower_threshold": tau_lo, "upper_threshold": tau_hi, "alpha": 0.05}
    store.write_config(cfg)

    ls_ltt_res = await client.post("/api/v1/review/label-sets", json={"name": "Wave3 LTT", "kind": "human"})
    assert ls_ltt_res.status_code == 201
    ls_ltt_id = ls_ltt_res.json()["id"]

    r_ltt = await client.post(
        "/api/v1/review/rounds",
        json={"label_set_id": ls_ltt_id, "sample_size": 10, "sampling_strategy": "oasis", "ltt_clerical_only": True},
    )
    assert r_ltt.status_code == 200, r_ltt.text
    ltt_ids = r_ltt.json()["record_ids"]
    assert ltt_ids
    for pid in ltt_ids:
        ep = _parse_pair_endpoints(str(pid))
        assert ep in pair_probs
        assert tau_lo < pair_probs[ep] < tau_hi

    cfg["ltt"] = {"enabled": True, "lower_threshold": 0.999998, "upper_threshold": 0.999999, "alpha": 0.05}
    store.write_config(cfg)
    r_empty = await client.post(
        "/api/v1/review/rounds",
        json={"label_set_id": ls_ltt_id, "sample_size": 4, "sampling_strategy": "oasis", "ltt_clerical_only": True},
    )
    assert r_empty.status_code == 422
    assert r_empty.json()["code"] == "LTT_CLERICAL_ZONE_EMPTY"


async def _verify_retrain_flag_forwarding(client: AsyncClient, store: ProjectStore, round_id: str) -> None:
    captured_params: list[dict[str, Any]] = []

    def _fake_submit(**kwargs: Any) -> str:
        captured_params.append(dict(kwargs["params"]))
        jid = f"job_retrain_{len(captured_params)}"
        with store.get_sqlite_session() as sess:
            sess.add(Job(id=jid, kind="retrain_round", status="queued", params_json=dict(kwargs["params"])))
            sess.commit()
        return jid

    with patch("fused_engine.api.routers.review.job_manager.submit_job", side_effect=_fake_submit):
        ret_true = await client.post(
            f"/api/v1/review/rounds/{round_id}/retrain", params={"exclude_suspected_mislabels": "true"}
        )
        ret_default = await client.post(f"/api/v1/review/rounds/{round_id}/retrain")
    assert ret_true.status_code == 202, ret_true.text
    assert ret_default.status_code == 202, ret_default.text
    assert captured_params[0]["exclude_suspected_mislabels"] is True
    assert captured_params[1]["exclude_suspected_mislabels"] is False


@pytest.mark.integration
@pytest.mark.asyncio
async def test_wave3_oasis_live_sampling_metrics_ltt_and_retrain_flag(client: AsyncClient, tmp_path: Path) -> None:
    """End-to-end Splink+DuckDB+SQLite proof of OASIS sampling, live sample_size>0, LTT clerical filter, and retrain flag."""
    store = _build_oasis_live_store(tmp_path)
    mv = store.get_active_or_latest_model()
    assert mv is not None
    pair_probs = _pool_pair_probabilities(store, mv.version)
    assert len(pair_probs) >= 8

    set_active_store(store)
    try:
        ls_res = await client.post("/api/v1/review/label-sets", json={"name": "Wave3 Active", "kind": "human"})
        assert ls_res.status_code == 201, ls_res.text
        round_id = await _verify_oasis_sampling_and_labels(client, store, ls_res.json()["id"], len(pair_probs))
        await _verify_ltt_clerical_filter(client, store, pair_probs)
        await _verify_retrain_flag_forwarding(client, store, round_id)
    finally:
        set_active_store(None)
        store.close()
