"""Accuracy & Preset Baseline Integration Tests (G-16, S-02)."""

from __future__ import annotations

import gc
import math
import os
import random
import statistics
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import duckdb
import pyarrow as pa
import pytest
import splink.comparison_library as cl
from fastapi import HTTPException
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st
from splink import SettingsCreator, block_on
from sqlalchemy import select as sa_select

from fused_engine.api.routers.dashboard import (
    get_dashboard_curves,
    get_dashboard_errors,
    get_dashboard_kpis,
    get_evaluation_report,
)
from fused_engine.api.routers.projects import load_project_dataset
from fused_engine.api.routers.review import auto_label_round, create_label_set
from fused_engine.cluster.runner import cluster_predictions, compute_bcubed_metrics, compute_pairwise_truth_metrics
from fused_engine.errors import FuseProblemError
from fused_engine.predict import block_pairs_chunked, run_predict_job, score_pairs_chunked
from fused_engine.review import sample_review_batch_cte
from fused_engine.schemas import LabelSetCreateRequest
from fused_engine.splink_layer._compat import verify_splink_compat
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.settings import compile_settings
from fused_engine.splink_layer.training import (
    build_splink_accuracy_chart_from_records,
    clamp_linker_probabilities,
    compute_horvitz_thompson_truth_space_from_scored,
    compute_splink_truth_space_from_scored,
    estimate_m_from_pairwise_labels,
    estimate_parameters_using_expectation_maximisation,
    estimate_u_using_random_sampling,
    evaluate_holdout_with_linker,
    extract_truth_space_metrics_at_threshold,
    score_holdout_labels_with_linker,
)
from fused_engine.sqlutil import resolve_input_tables, sql_str
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore
from fused_engine.training import rollback_model_version, run_retrain_round_job, run_training_job
from tests.conftest import capped_examples

DATASETS_DIR = Path(__file__).resolve().parents[3] / "resources" / "datasets"


def _comp_as_dict(creator: Any) -> dict[str, Any]:
    return cast("dict[str, Any]", cast("Any", creator.get_comparison("duckdb")).as_dict())


def _spec_values_len(spec: dict[str, Any]) -> int:
    data = spec.get("data")
    assert isinstance(data, dict)
    vals = data.get("values")
    assert isinstance(vals, list)
    return len(vals)


def _assert_settings_clamped(settings: dict[str, Any]) -> None:
    prior = settings.get("probability_two_random_records_match")
    assert isinstance(prior, (int, float))
    assert 1e-9 <= float(prior) <= 1.0 - 1e-9
    comps = settings.get("comparisons")
    assert isinstance(comps, list)
    assert len(comps) > 0
    checked_levels = 0
    for comp in comps:
        if not isinstance(comp, dict):
            continue
        for lvl in comp.get("comparison_levels", []):
            if not isinstance(lvl, dict) or lvl.get("is_null_level"):
                continue
            for key in ("m_probability", "u_probability"):
                prob = lvl.get(key)
                if isinstance(prob, (int, float)):
                    assert 1e-6 <= float(prob) <= 1.0 - 1e-6
                    checked_levels += 1
    assert checked_levels > 0


def _extract_nonnull_mu(linker: Any) -> list[tuple[float, float]]:
    settings_dict = cast("dict[str, Any]", cast("Any", linker._settings_obj).as_dict())
    out: list[tuple[float, float]] = []
    for comp in settings_dict["comparisons"]:
        for lvl in comp["comparison_levels"]:
            if not lvl.get("is_null_level"):
                out.append((float(lvl["m_probability"]), float(lvl["u_probability"])))
    return out


def _compute_brier_and_f1(
    con: duckdb.DuckDBPyConnection, scored_files: list[Path], src_name: str, view_tag: str
) -> tuple[float, float]:
    pq_list = ", ".join(sql_str(p) for p in scored_files)
    scored_view = f"scored_{view_tag}"
    truth_view = f"truth_{view_tag}"
    con.execute(f"CREATE OR REPLACE VIEW {scored_view} AS SELECT * FROM read_parquet([{pq_list}])")
    con.execute(
        f'CREATE OR REPLACE VIEW {truth_view} AS SELECT {sql_str(src_name)} AS source_dataset, CAST(unique_id AS VARCHAR) AS unique_id, CAST(cluster AS VARCHAR) AS cluster FROM "src_{src_name}"'
    )
    pw0 = compute_pairwise_truth_metrics(
        con, scored_table=scored_view, truth_table=truth_view, truth_col="cluster", threshold_weight=0.0
    )
    pw_opt = compute_pairwise_truth_metrics(
        con,
        scored_table=scored_view,
        truth_table=truth_view,
        truth_col="cluster",
        threshold_weight=float(pw0["optimal_threshold_weight"]),
    )
    brier_row = con.execute(
        f"SELECT AVG(POWER(CAST(s.match_probability AS DOUBLE) - CASE WHEN l.cluster IS NOT NULL AND l.cluster = r.cluster THEN 1.0 ELSE 0.0 END, 2)) "
        f'FROM {scored_view} s JOIN "src_{src_name}" l ON CAST(s.unique_id_l AS VARCHAR) = CAST(l.unique_id AS VARCHAR) '
        f'JOIN "src_{src_name}" r ON CAST(s.unique_id_r AS VARCHAR) = CAST(r.unique_id AS VARCHAR)'
    ).fetchone()
    assert brier_row is not None
    assert brier_row[0] is not None
    return float(brier_row[0]), float(pw_opt["f1"])


def _make_job_ctx(store: ProjectStore, job_id: str, params: dict[str, Any]) -> Any:
    ctx = MagicMock(store=store, job_id=job_id, params=params)
    ctx.is_checkpoint_done.return_value = False
    ctx.get_duckdb_cursor.side_effect = store.get_duckdb_cursor
    return ctx


def _verify_positive_only_m_estimation(
    con: duckdb.DuckDBPyConnection, src_name: str, v1_settings: dict[str, Any], tmp_path: Path
) -> None:
    extreme_comp = _comp_as_dict(cl.ExactMatch("first_name"))
    for lvl in extreme_comp["comparison_levels"]:
        if not lvl.get("is_null_level"):
            is_else = "ELSE" in str(lvl.get("sql_condition"))
            lvl["m_probability"] = 1e-12 if is_else else 1.0 - 1e-12
            lvl["u_probability"] = 1.0 - 1e-12 if is_else else 1e-12
    extreme_linker = create_splink_linker(
        con,
        {src_name: f"src_{src_name}"},
        {
            "link_type": "dedupe_only",
            "unique_id_column_name": "unique_id",
            "probability_two_random_records_match": 1e-15,
            "comparisons": [extreme_comp],
        },
        tmp_path / "clamp_work",
        validate_settings=False,
    )
    extreme_linker = clamp_linker_probabilities(extreme_linker)
    _assert_settings_clamped(cast("dict[str, Any]", cast("Any", extreme_linker._settings_obj).as_dict()))

    con.execute(
        f"CREATE OR REPLACE TABLE _cal_pos_only AS "
        f"SELECT l.unique_id AS unique_id_l, r.unique_id AS unique_id_r, {sql_str(src_name)} AS source_dataset_l, {sql_str(src_name)} AS source_dataset_r, 1.0::DOUBLE AS clerical_match_score "
        f'FROM "src_{src_name}" l JOIN "src_{src_name}" r ON l.unique_id < r.unique_id AND l.cluster IS NOT NULL AND l.cluster = r.cluster LIMIT 30; '
        f"CREATE OR REPLACE TABLE _cal_neg_only AS "
        f"SELECT l.unique_id AS unique_id_l, r.unique_id AS unique_id_r, {sql_str(src_name)} AS source_dataset_l, {sql_str(src_name)} AS source_dataset_r, 0.0::DOUBLE AS clerical_match_score "
        f'FROM "src_{src_name}" l JOIN "src_{src_name}" r ON l.unique_id < r.unique_id AND l.cluster IS NOT NULL AND r.cluster IS NOT NULL AND l.cluster != r.cluster LIMIT 40; '
        f"CREATE OR REPLACE TABLE _cal_mixed AS SELECT * FROM _cal_pos_only UNION ALL SELECT * FROM _cal_neg_only;"
    )
    lnk_pos = create_splink_linker(
        con, {src_name: f"src_{src_name}"}, v1_settings, tmp_path / "m_pos", validate_settings=False
    )
    lnk_mix = create_splink_linker(
        con, {src_name: f"src_{src_name}"}, v1_settings, tmp_path / "m_mix", validate_settings=False
    )
    lnk_pos = estimate_m_from_pairwise_labels(lnk_pos, "_cal_pos_only")
    lnk_mix = estimate_m_from_pairwise_labels(lnk_mix, "_cal_mixed")
    mu_pos = _extract_nonnull_mu(lnk_pos)
    mu_mix = _extract_nonnull_mu(lnk_mix)
    assert len(mu_pos) == len(mu_mix)
    for (mp, up), (mm, um) in zip(mu_pos, mu_mix, strict=True):
        assert 1e-6 <= mp <= 1.0 - 1e-6
        assert 1e-6 <= up <= 1.0 - 1e-6
        assert mp == pytest.approx(mm, abs=1e-12)
        assert up == pytest.approx(um, abs=1e-12)

    with pytest.raises(ValueError, match=r"0 clerical_match_score >= 0\.5 rows"):
        estimate_m_from_pairwise_labels(lnk_pos, "_cal_neg_only")


def test_fake_1000_calibration_clamping_and_positive_only_label_invariants(tmp_path: Path) -> None:
    """Commit-gated deterministic calibration, probability clamping, and positive-only estimate_m proof on fake_1000.

    No wall-clock budget here: this runs under coverage tracing in the default suite; perf budgets live in `accuracy`/`lowmem` tests.
    """
    with ProjectStore.open_project(tmp_path / "cal_fake_1000") as store:
        load_res = load_project_dataset("fake_1000", store=store)
        assert load_res.preset_applied is True
        src_name = load_res.sources[0]

        run_training_job(_make_job_ctx(store, "cal_em", {"kind": "em", "seed": 42, "max_pairs": 50_000}))
        run_predict_job(_make_job_ctx(store, "cal_pred_v1", {"mode": "full", "score_floor": -10.0, "seed": 42}))

        with store.get_sqlite_session() as sess:
            v1 = sess.scalar(sa_select(ModelVersion).where(ModelVersion.version == "v1"))
            assert v1 is not None
            v1_settings = {k: v for k, v in v1.settings_json.items() if not str(k).startswith("__fuse_")}
        _assert_settings_clamped(v1_settings)

        con = store.get_duckdb_cursor()
        _verify_positive_only_m_estimation(con, src_name, v1_settings, tmp_path)

        # Active-learning calibration check: Brier score and Pairwise F1 do not degrade
        v1_files = sorted(store.project_dir.glob("pairs/*/scored/v1/*.parquet"))
        assert v1_files
        brier_v1, f1_v1 = _compute_brier_and_f1(con, v1_files, src_name, "cal_v1")

        ls = create_label_set(LabelSetCreateRequest(name="Calibration Oracle", kind="simulation"), store=store)
        rep_pairs = con.execute(
            f"SELECT CAST(unique_id_l AS VARCHAR), CAST(unique_id_r AS VARCHAR) FROM read_parquet([{', '.join(sql_str(p) for p in v1_files)}]) ORDER BY hash(unique_id_l, unique_id_r) LIMIT 50"
        ).fetchall()
        batch = sample_review_batch_cte(con, v1_files, batch_size=20, threshold_weight=0.0, seed=42)
        pair_ids = list(
            dict.fromkeys(
                [*(f"{r[0]}:{r[1]}" for r in rep_pairs), *(f"{r['unique_id']}:{r['best_candidate_id']}" for r in batch)]
            )
        )
        round_id = str(uuid.uuid4())
        with store.get_sqlite_session() as sess:
            sess.add(
                ReviewRound(
                    id=round_id,
                    label_set_id=ls.id,
                    model_in_version="v1",
                    record_ids_json=pair_ids,
                    started_at=datetime.now(UTC),
                )
            )
            sess.commit()
        assert auto_label_round(round_id, store=store).status == "ready_to_retrain"
        run_retrain_round_job(
            _make_job_ctx(
                store, "cal_retrain", {"round_id": round_id, "label_set_id": ls.id, "kind": "retrain_round", "seed": 42}
            )
        )

        with store.get_sqlite_session() as sess:
            v2 = sess.scalar(sa_select(ModelVersion).where(ModelVersion.version == "v2"))
            assert v2 is not None
            _assert_settings_clamped(v2.settings_json)

        run_predict_job(
            _make_job_ctx(
                store, "cal_pred_v2", {"mode": "full", "model_version": "v2", "score_floor": -10.0, "seed": 42}
            )
        )
        v2_files = sorted(store.project_dir.glob("pairs/*/scored/v2/*.parquet"))
        assert v2_files
        brier_v2, f1_v2 = _compute_brier_and_f1(con, v2_files, src_name, "cal_v2")
        assert f1_v2 >= 0.90
        assert f1_v2 >= f1_v1 - 1e-3
        assert brier_v2 <= brier_v1 + 1e-3


def _exact_u_map(settings_json: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for comp in settings_json.get("comparisons", []):
        lvs = [lv for lv in comp.get("comparison_levels", []) if not lv.get("is_null_level")]
        if lvs:
            out[str(comp["output_column_name"])] = float(lvs[0]["u_probability"])
    return out


def _run_unsupervised_preset(tmp_path: Path, dataset_id: str) -> dict[str, Any]:
    proj_dir = tmp_path / f"bench_{dataset_id}"
    store = ProjectStore(proj_dir)
    store.initialize_layout(f"Bench {dataset_id}")
    try:
        load_res = load_project_dataset(dataset_id, store=store)
        assert load_res.preset_applied is True
        run_training_job(_make_job_ctx(store, f"train_{dataset_id}", {"kind": "em", "seed": 42}))
        run_predict_job(_make_job_ctx(store, f"pred_{dataset_id}", {"mode": "full", "score_floor": -10.0, "seed": 42}))
        con = store.get_duckdb_cursor()
        cfg = store.read_config()
        input_tables = resolve_input_tables(con, cfg)
        scored_files = sorted(proj_dir.glob("pairs/*/scored/*/*.parquet"))
        assert scored_files, f"No scored parquet files for {dataset_id}"
        con.execute(
            f"CREATE OR REPLACE VIEW scored_bench AS SELECT * FROM read_parquet([{', '.join(sql_str(p) for p in scored_files)}])"
        )
        parts = [
            f'SELECT {sql_str(s)} AS source_dataset, CAST(unique_id AS VARCHAR) AS unique_id, CAST(cluster AS VARCHAR) AS cluster FROM "src_{s}"'
            for s in load_res.sources
        ]
        con.execute(f"CREATE OR REPLACE VIEW truth_bench AS {' UNION ALL '.join(parts)}")
        pw0 = compute_pairwise_truth_metrics(
            con, scored_table="scored_bench", truth_table="truth_bench", truth_col="cluster", threshold_weight=0.0
        )
        opt_tw = float(pw0["optimal_threshold_weight"])
        pw_opt = compute_pairwise_truth_metrics(
            con, scored_table="scored_bench", truth_table="truth_bench", truth_col="cluster", threshold_weight=opt_tw
        )
        is_lo = cfg.get("link_mode") in ("link", "link_only")
        best_b3: dict[str, float] = {"b3_precision": 0.0, "b3_recall": 0.0, "b3_f1": -1.0}
        for c_tw in [opt_tw] if is_lo else [opt_tw, opt_tw + 1.0, opt_tw + 2.0, opt_tw + 3.0]:
            cluster_predictions(
                con,
                scored_table="scored_bench",
                threshold_match_weight=c_tw,
                output_table="clusters_bench",
                single_best_links=is_lo,
                input_tables=list(input_tables.values()),
            )
            b3_c = compute_bcubed_metrics(
                con, clustered_table="clusters_bench", truth_table="truth_bench", truth_col="cluster"
            )
            if b3_c["b3_f1"] > best_b3["b3_f1"]:
                best_b3 = b3_c
        return {
            "dataset": dataset_id,
            "rows": load_res.row_count,
            "mode": cfg.get("link_mode"),
            "optimal_threshold_weight": opt_tw,
            **{k: pw_opt[k] for k in ("f1", "precision", "recall", "f0_5", "f2", "mcc", "pr_auc")},
            **best_b3,
        }
    finally:
        store.close()
        gc.collect()


@pytest.mark.accuracy
class TestUnsupervisedPresetBaselines:
    @pytest.mark.parametrize(
        ("preset_name", "expected_min_f1", "expected_min_b3_f1"),
        [
            ("fake_1000", 0.90, 0.95),
            ("febrl3", 0.99, 0.99),
            ("febrl3_link_and_dedupe", 0.99, 0.99),
            ("febrl4", 0.99, 0.99),
            ("historical_50k", 0.82, 0.90),
            ("transactions_origin_destination", 0.85, 0.94),
        ],
    )
    def test_all_five_unsupervised_preset_baselines(
        self, tmp_path: Path, preset_name: str, expected_min_f1: float, expected_min_b3_f1: float
    ) -> None:
        result = _run_unsupervised_preset(tmp_path, preset_name)
        assert result["f1"] >= expected_min_f1
        assert result["b3_f1"] >= expected_min_b3_f1

    def test_fake_1000_five_round_simulation_auto_label_retrain(self, tmp_path: Path) -> None:
        proj_dir = tmp_path / "sim_fake_1000"
        store = ProjectStore(proj_dir)
        store.initialize_layout("Sim fake_1000")
        try:
            load_res = load_project_dataset("fake_1000", store=store)
            assert load_res.preset_applied is True
            run_training_job(_make_job_ctx(store, "train_init", {"kind": "em", "seed": 42}))
            run_predict_job(_make_job_ctx(store, "pred_init", {"mode": "full", "score_floor": -10.0, "seed": 42}))
            ls = create_label_set(LabelSetCreateRequest(name="Simulation Oracle", kind="simulation"), store=store)
            con = store.get_duckdb_cursor()
            scored_files = sorted(proj_dir.glob("pairs/*/scored/*/*.parquet"))
            assert scored_files
            top_rows = con.execute(
                f"SELECT CAST(unique_id_l AS VARCHAR), CAST(unique_id_r AS VARCHAR) FROM read_parquet([{', '.join(sql_str(p) for p in scored_files)}]) ORDER BY match_weight DESC LIMIT 5"
            ).fetchall()
            seed_pair_ids = [f"{r[0]}:{r[1]}" for r in top_rows]
            seen_uids: list[str] = []
            completed_rr: ReviewRound | None = None
            for r_idx in range(1, 6):
                batch = sample_review_batch_cte(
                    con, scored_files, batch_size=10, threshold_weight=0.0, seed=42 + r_idx, seen_uids=seen_uids
                )
                assert batch
                seen_uids.extend(str(r["unique_id"]) for r in batch)
                pair_ids = (seed_pair_ids if r_idx == 1 else []) + [
                    f"{r['unique_id']}:{r['best_candidate_id']}" for r in batch
                ]
                round_id = str(uuid.uuid4())
                with store.get_sqlite_session() as s:
                    mv = s.scalar(sa_select(ModelVersion).where(ModelVersion.applied.is_(True)))
                    assert mv is not None
                    s.add(
                        ReviewRound(
                            id=round_id,
                            label_set_id=ls.id,
                            model_in_version=mv.version,
                            record_ids_json=pair_ids,
                            started_at=datetime.now(UTC),
                        )
                    )
                    s.commit()
                assert auto_label_round(round_id, store=store).status == "ready_to_retrain"
                run_retrain_round_job(
                    _make_job_ctx(
                        store,
                        f"retrain_r{r_idx}",
                        {"round_id": round_id, "label_set_id": ls.id, "kind": "retrain_round", "seed": 42 + r_idx},
                    )
                )
                with store.get_sqlite_session() as s:
                    completed_rr = s.get(ReviewRound, round_id)
                    assert completed_rr is not None
                    assert completed_rr.status == "completed"
                    assert completed_rr.model_out_version is not None
                    rollback_model_version(s, store, target_version=completed_rr.model_out_version)
            run_predict_job(_make_job_ctx(store, "pred_final", {"mode": "full", "score_floor": -10.0, "seed": 42}))
            assert completed_rr is not None
            assert completed_rr.model_out_version is not None
            f_files = sorted(proj_dir.glob(f"pairs/*/scored/{completed_rr.model_out_version}/*.parquet"))
            assert f_files
            _, f1_final = _compute_brier_and_f1(con, f_files, load_res.sources[0], "sim_final")
            assert f1_final >= 0.90
        finally:
            store.close()
            gc.collect()


@pytest.fixture
def fake_1000_table(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> tuple[duckdb.DuckDBPyConnection, str]:
    ephemeral_duckdb_con.execute(
        f"CREATE TABLE fake_1000 AS SELECT * FROM read_parquet('{(DATASETS_DIR / 'fake_1000.parquet').as_posix()}')"
    )
    return ephemeral_duckdb_con, "fake_1000"


@pytest.mark.accuracy
class TestRealWorldFake1000Pipeline:
    def test_rw1_fake_1000_full_deduplication_pipeline(
        self, fake_1000_table: tuple[duckdb.DuckDBPyConnection, str], tmp_path: Path
    ) -> None:
        con, tbl = fake_1000_table
        settings = SettingsCreator(
            link_type="dedupe_only",
            blocking_rules_to_generate_predictions=[block_on("first_name"), block_on("surname")],
            comparisons=[
                cl.NameComparison("first_name"),
                cl.NameComparison("surname"),
                cl.ExactMatch("dob"),
                cl.ExactMatch("city").configure(term_frequency_adjustments=True),
                cl.ExactMatch("email"),
            ],
            retain_intermediate_calculation_columns=True,
        )
        linker = create_splink_linker(
            con=con, input_tables={tbl: tbl}, settings=settings, temp_dir=tmp_path / "splink_work"
        )
        linker.table_management.compute_tf_table("city")
        linker = estimate_u_using_random_sampling(linker, max_pairs=10000, seed=42)
        _, linker = estimate_parameters_using_expectation_maximisation(
            linker, training_rule="l.first_name = r.first_name AND l.surname = r.surname"
        )
        _, linker = estimate_parameters_using_expectation_maximisation(linker, training_rule="l.dob = r.dob")
        b_dir = tmp_path / "blocked"
        s_dir = tmp_path / "scored"
        block_pairs_chunked(
            con=con,
            table_name=tbl,
            output_dir=b_dir,
            num_chunks=2,
            linker=linker,
            rules=["l.first_name = r.first_name", "l.surname = r.surname"],
        )
        score_pairs_chunked(con=con, blocked_dir=b_dir, output_dir=s_dir, linker=linker, threshold_match_weight=-5.0)
        summary = cluster_predictions(
            con=con, scored_dir=s_dir, threshold_match_weight=0.0, output_table="clusters_v1", input_tables=[tbl]
        )
        assert summary.total_records == 1000
        assert 100 <= summary.total_clusters <= 950

    def test_rw2_fake_1000_ground_truth_cluster_accuracy(
        self, fake_1000_table: tuple[duckdb.DuckDBPyConnection, str], tmp_path: Path
    ) -> None:
        con, tbl = fake_1000_table
        settings = SettingsCreator(
            link_type="dedupe_only",
            blocking_rules_to_generate_predictions=[block_on("first_name"), block_on("surname"), block_on("dob")],
            comparisons=[
                cl.NameComparison("first_name"),
                cl.NameComparison("surname"),
                cl.ExactMatch("dob"),
                cl.ExactMatch("email"),
            ],
        )
        linker = create_splink_linker(con, {tbl: tbl}, settings, tmp_path / "acc_work")
        linker = estimate_u_using_random_sampling(linker, max_pairs=10000, seed=42)
        _, linker = estimate_parameters_using_expectation_maximisation(linker, training_rule="l.email = r.email")
        pt = linker.inference.predict(threshold_match_weight=0.0).physical_name
        ev = con.execute(
            f"SELECT COUNT(*), SUM(CASE WHEN l.cluster = r.cluster THEN 1 ELSE 0 END) FROM {pt} p JOIN {tbl} l ON p.unique_id_l = l.unique_id JOIN {tbl} r ON p.unique_id_r = r.unique_id"
        ).fetchone()
        assert ev is not None
        assert ev[0] == 0 or (ev[1] / ev[0]) >= 0.65

    def test_rw3_transactions_two_source_link_only(self, tmp_path: Path) -> None:
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                f"CREATE TABLE trans_orig AS SELECT * FROM read_parquet('{(DATASETS_DIR / 'transactions_origin.parquet').as_posix()}') LIMIT 500; "
                f"CREATE TABLE trans_dest AS SELECT * FROM read_parquet('{(DATASETS_DIR / 'transactions_destination.parquet').as_posix()}') LIMIT 500"
            )
            tc = next(c[0] for c in con.execute("DESCRIBE trans_orig").fetchall() if c[0] != "unique_id")
            lv = [
                {"sql_condition": f'"{tc}_l" IS NULL OR "{tc}_r" IS NULL', "is_null_level": True},
                {"sql_condition": f'"{tc}_l" = "{tc}_r"'},
                {"sql_condition": "ELSE"},
            ]
            settings = compile_settings(
                {
                    "link_type": "link_only",
                    "blocking_rules": [f"l.{tc} = r.{tc}"],
                    "comparisons": [{"output_column_name": tc, "comparison_levels": lv}],
                }
            )
            assert (
                create_splink_linker(
                    con=con,
                    input_tables={"origin": "trans_orig", "destination": "trans_dest"},
                    settings=settings,
                    temp_dir=tmp_path / "link_only_work",
                )
                is not None
            )
        finally:
            con.close()

    def test_rw4_10k_synthetic_benchmark_performance_and_memory(self, tmp_path: Path) -> None:
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                "CREATE TABLE synth_10k AS SELECT i AS unique_id, 'First_'||(i%200) AS first_name, 'Surname_'||(i%500) AS surname, '19'||(50+(i%50))||'-01-01' AS dob, 'City_'||(i%50) AS city FROM range(1,10001) t(i)"
            )
            t0 = time.perf_counter()
            settings = SettingsCreator(
                link_type="dedupe_only",
                blocking_rules_to_generate_predictions=[block_on("surname", "first_name")],
                comparisons=[
                    cl.ExactMatch("first_name"),
                    cl.ExactMatch("surname"),
                    cl.ExactMatch("dob"),
                    cl.ExactMatch("city"),
                ],
            )
            linker = create_splink_linker(con, {"synth_10k": "synth_10k"}, settings, tmp_path / "perf_work")
            linker = estimate_u_using_random_sampling(linker, max_pairs=50000, seed=42)
            b_dir = tmp_path / "perf_blocked"
            s_dir = tmp_path / "perf_scored"
            block_pairs_chunked(
                con,
                "synth_10k",
                b_dir,
                num_chunks=2,
                linker=linker,
                rules=["l.surname = r.surname AND l.first_name = r.first_name"],
            )
            score_pairs_chunked(con, b_dir, s_dir, linker, threshold_match_weight=-5.0)
            assert (time.perf_counter() - t0) < 30.0
        finally:
            con.close()


_HT_PAIR_STRATEGY = st.tuples(
    st.floats(min_value=-15.0, max_value=15.0, allow_nan=False, allow_infinity=False),
    st.sampled_from([0.0, 1.0]),
    st.booleans(),
    st.integers(min_value=0, max_value=3),
)


def _seed_holdout_e2e_store(
    store: ProjectStore, con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> tuple[Any, list[tuple[str, str, float, int]], list[int], str, str]:
    load_res = load_project_dataset("fake_1000", store=store)
    src_name = load_res.sources[0]
    cfg = store.read_config()
    for s_entry in cfg.get("sources", []):
        if isinstance(s_entry, dict):
            s_entry["truth_col"] = "__none__"
    store.write_config(cfg)

    run_training_job(_make_job_ctx(store, "train_ho", {"kind": "em", "seed": 42}))
    run_predict_job(_make_job_ctx(store, "pred_ho", {"mode": "full", "score_floor": -4.0, "seed": 42}))

    with store.get_sqlite_session() as s:
        mv = s.scalar(sa_select(ModelVersion).where(ModelVersion.applied.is_(True)))
        assert mv is not None
        clean_settings = {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}
        mv_ver = mv.version

    linker = create_splink_linker(
        con, {src_name: f"src_{src_name}"}, clean_settings, tmp_path / "lnk_tmp", validate_settings=False
    )
    cand_rows = con.execute(
        f'SELECT l.unique_id, r.unique_id FROM "src_{src_name}" l JOIN "src_{src_name}" r ON l.unique_id < r.unique_id AND (l.first_name = r.first_name OR l.surname = r.surname OR l.city = r.city) LIMIT 300'
    ).fetchall()
    con.register(
        "_cand_lbls",
        pa.table(
            {
                "unique_id_l": [int(r[0]) for r in cand_rows],
                "unique_id_r": [int(r[1]) for r in cand_rows],
                "clerical_match_score": [0.0 for _ in cand_rows],
            }
        ),
    )
    unfloored = score_holdout_labels_with_linker(linker, "_cand_lbls")
    con.unregister("_cand_lbls")

    by_band: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    for r in unfloored:
        mw = float(r["match_weight"])
        b = 0 if mw < -4.0 else (1 if mw < 0.0 else (2 if mw < 4.0 else 3))
        if len(by_band[b]) < 4:
            by_band[b].append(r)
    assert len(by_band[0]) >= 2
    assert len(by_band[3]) >= 2

    holdout_specs: list[tuple[str, str, float, int]] = [
        (str(by_band[0][0]["uid_l"]), str(by_band[0][0]["uid_r"]), 1.0, 0),
        (str(by_band[0][1]["uid_l"]), str(by_band[0][1]["uid_r"]), 0.0, 0),
        (str(by_band[3][0]["uid_l"]), str(by_band[3][0]["uid_r"]), 1.0, 3),
        (str(by_band[3][1]["uid_l"]), str(by_band[3][1]["uid_r"]), 0.0, 3),
    ]
    if by_band[1]:
        holdout_specs.append((str(by_band[1][0]["uid_l"]), str(by_band[1][0]["uid_r"]), 0.0, 1))
    if by_band[2]:
        holdout_specs.append((str(by_band[2][0]["uid_l"]), str(by_band[2][0]["uid_r"]), 1.0, 2))

    pair_band = {f"{src_name}:::{ul}:::{src_name}:::{ur}": b for ul, ur, _sc, b in holdout_specs}
    n_pop = [5000, 500 if by_band[1] else 0, 100 if by_band[2] else 0, 20]
    ho_ls_id = str(uuid.uuid4())
    hu_ls_id = str(uuid.uuid4())
    ho_round_id = str(uuid.uuid4())
    with store.get_sqlite_session() as s:
        s.add(LabelSet(id=ho_ls_id, name="Holdout 4-Band", kind="holdout"))
        s.add(LabelSet(id=hu_ls_id, name="Human Active Learning", kind="human"))
        s.flush()
        s.add(
            ReviewRound(
                id=ho_round_id,
                label_set_id=ho_ls_id,
                model_in_version=mv_ver,
                status="in_progress",
                record_ids_json=[f"{src_name}:::{ul}:::{src_name}:::{ur}" for ul, ur, _, _ in holdout_specs],
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": n_pop,
                    "n_sampled": [2, int(bool(by_band[1])), int(bool(by_band[2])), 2],
                    "pair_band": pair_band,
                },
            )
        )
        s.flush()
        for ul, ur, score, _b in holdout_specs[:-1]:
            s.add(
                Label(
                    label_set_id=ho_ls_id,
                    round_id=ho_round_id,
                    uid_l=ul,
                    src_l=src_name,
                    uid_r=ur,
                    src_r=src_name,
                    clerical_match_score=score,
                    reviewer="oracle",
                    model_version=mv_ver,
                    queue_source="holdout",
                )
            )
        s.add(
            Label(
                label_set_id=hu_ls_id,
                uid_l=str(by_band[3][0]["uid_l"]),
                src_l=src_name,
                uid_r=str(by_band[3][0]["uid_r"]),
                src_r=src_name,
                clerical_match_score=1.0,
                reviewer="human",
                model_version=mv_ver,
                queue_source="uncertain",
            )
        )
        s.commit()
    return linker, holdout_specs, n_pop, ho_ls_id, ho_round_id


@pytest.mark.accuracy
class TestHorvitzThompsonHoldoutEvaluation:
    def test_splink_compat_exposes_quarantined_holdout_symbols(self) -> None:
        compat = verify_splink_compat()
        assert compat["compatible"] is True
        checked = set(compat["checked_symbols"])
        assert "predictions_from_sample_of_pairwise_labels_sql" in checked
        assert "enqueue_df_concat_with_tf" in checked

    @hyp_settings(max_examples=capped_examples(40), deadline=None)
    @given(
        pairs=st.lists(_HT_PAIR_STRATEGY, min_size=4, max_size=40),
        scale=st.floats(min_value=1.5, max_value=25.0, allow_nan=False, allow_infinity=False),
    )
    def test_unit_weights_match_unweighted_splink_and_scale_invariance(
        self, pairs: list[tuple[float, float, bool, int]], scale: float
    ) -> None:
        seeded = [(5.0, 1.0, True, 3), (-6.0, 0.0, True, 0), *pairs]
        decided_by_band: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
        for _mw, _cms, _fb, b_id in seeded:
            decided_by_band[b_id] += 1
        unit_pops = [decided_by_band[h] for h in range(4)]
        scaled_pops = [float(decided_by_band[h]) * scale for h in range(4)]

        con = duckdb.connect(":memory:")
        try:
            con.register(
                "_hyp_obs",
                pa.table(
                    {
                        "match_weight": [p[0] for p in seeded],
                        "clerical_match_score": [p[1] for p in seeded],
                        "found_by_blocking_rules": [p[2] for p in seeded],
                        "band_id": [p[3] for p in seeded],
                    }
                ),
            )
            obs_sql = "SELECT clerical_match_score, match_weight, found_by_blocking_rules, band_id FROM _hyp_obs"
            unw_sql = "SELECT clerical_match_score, match_weight, found_by_blocking_rules FROM _hyp_obs"

            ht_unit_recs = compute_horvitz_thompson_truth_space_from_scored(
                con, obs_sql, unit_pops, match_weight_round_to_nearest=None
            )
            splink_recs = compute_splink_truth_space_from_scored(con, unw_sql, match_weight_round_to_nearest=None)
            ht_scaled_recs = compute_horvitz_thompson_truth_space_from_scored(
                con, obs_sql, scaled_pops, match_weight_round_to_nearest=None
            )

            m_unit = extract_truth_space_metrics_at_threshold(ht_unit_recs, threshold_weight=0.0)
            m_splink = extract_truth_space_metrics_at_threshold(splink_recs, threshold_weight=0.0)
            m_scaled = extract_truth_space_metrics_at_threshold(ht_scaled_recs, threshold_weight=0.0)

            assert len(ht_unit_recs) == len(splink_recs)
            for hr, sr in zip(ht_unit_recs, splink_recs, strict=True):
                for col in (
                    "truth_threshold",
                    "tp",
                    "fp",
                    "tn",
                    "fn",
                    "precision",
                    "recall",
                    "f1",
                    "f0_5",
                    "f2",
                    "phi",
                ):
                    assert float(hr[col]) == pytest.approx(float(sr[col]), abs=1e-6)
            for k in ("precision", "recall", "f1", "f0_5", "f2", "mcc", "pr_auc"):
                assert m_unit[k] == pytest.approx(m_splink[k], abs=1e-6)
                assert m_scaled[k] == pytest.approx(m_unit[k], abs=1e-6)
        finally:
            con.close()

    def test_synthetic_4band_holdout_recovers_population_metrics_vs_naive_bias(self) -> None:
        n_pop = [10_000, 1_000, 200, 100]
        rows: list[tuple[float, float, int]] = [
            *((-10.0, 0.0, 0) for _ in range(9)),
            (-5.0, 1.0, 0),
            *((-2.0, 0.0, 1) for _ in range(8)),
            *((-1.0, 1.0, 1) for _ in range(2)),
            *((1.0, 0.0, 2) for _ in range(5)),
            *((2.0, 1.0, 2) for _ in range(5)),
            (5.0, 0.0, 3),
            *((8.0, 1.0, 3) for _ in range(9)),
        ]
        con = duckdb.connect(":memory:")
        try:
            con.register(
                "_synth_ho",
                pa.table(
                    {
                        "match_weight": [r[0] for r in rows],
                        "clerical_match_score": [r[1] for r in rows],
                        "found_by_blocking_rules": [True for _ in rows],
                        "band_id": [r[2] for r in rows],
                    }
                ),
            )
            partial_recs = compute_horvitz_thompson_truth_space_from_scored(
                con,
                "SELECT clerical_match_score, match_weight, found_by_blocking_rules, band_id FROM _synth_ho WHERE band_id >= 2",
                n_pop,
                match_weight_round_to_nearest=None,
            )
            assert partial_recs == []
            assert extract_truth_space_metrics_at_threshold(partial_recs)["recall"] == 0.0

            naive_recs = compute_splink_truth_space_from_scored(
                con,
                "SELECT clerical_match_score, match_weight, found_by_blocking_rules FROM _synth_ho",
                match_weight_round_to_nearest=None,
            )
            naive_m = extract_truth_space_metrics_at_threshold(naive_recs, threshold_weight=0.0)

            ht_recs = compute_horvitz_thompson_truth_space_from_scored(
                con,
                "SELECT clerical_match_score, match_weight, found_by_blocking_rules, band_id FROM _synth_ho",
                n_pop,
                match_weight_round_to_nearest=None,
            )
            ht_m = extract_truth_space_metrics_at_threshold(ht_recs, threshold_weight=0.0)
            row_at_0 = min(
                (r for r in ht_recs if float(r["truth_threshold"]) >= 0.0), key=lambda r: float(r["truth_threshold"])
            )
            pr_spec = build_splink_accuracy_chart_from_records(ht_recs, "precision_recall")
            roc_spec = build_splink_accuracy_chart_from_records(ht_recs, "roc")

            assert naive_m["precision"] == pytest.approx(14.0 / 20.0, abs=1e-5)
            assert naive_m["recall"] == pytest.approx(14.0 / 17.0, abs=1e-5)

            assert float(row_at_0["tp"]) == pytest.approx(190.0, abs=1e-6)
            assert float(row_at_0["fp"]) == pytest.approx(110.0, abs=1e-6)
            assert float(row_at_0["fn"]) == pytest.approx(1200.0, abs=1e-6)
            assert float(row_at_0["tn"]) == pytest.approx(9800.0, abs=1e-6)
            exp_p = 190.0 / 300.0
            exp_r = 190.0 / 1390.0
            exp_f1 = 380.0 / 1690.0
            exp_f05 = (1.25 * 190.0) / (1.25 * 190.0 + 0.25 * 1200.0 + 110.0)
            exp_f2 = (5.0 * 190.0) / (5.0 * 190.0 + 4.0 * 1200.0 + 110.0)
            assert ht_m["precision"] == pytest.approx(exp_p, abs=1e-5)
            assert ht_m["recall"] == pytest.approx(exp_r, abs=1e-5)
            assert ht_m["f1"] == pytest.approx(exp_f1, abs=1e-5)
            assert ht_m["f0_5"] == pytest.approx(exp_f05, abs=1e-5)
            assert ht_m["f2"] == pytest.approx(exp_f2, abs=1e-5)
            assert 0.0 < ht_m["pr_auc"] < naive_m["pr_auc"]
            assert _spec_values_len(pr_spec) == len(ht_recs)
            assert _spec_values_len(roc_spec) == len(ht_recs)
        finally:
            con.close()

    def test_end_to_end_splink_unfloored_holdout_dashboard_and_charts(self, tmp_path: Path) -> None:
        with ProjectStore.open_project(tmp_path / "holdout_e2e") as store:
            con = store.get_duckdb_cursor()
            linker, holdout_specs, n_pop, ho_ls_id, ho_round_id = _seed_holdout_e2e_store(store, con, tmp_path)
            src_name = str(store.read_config()["sources"][0]["name"])

            assert get_dashboard_kpis(store=store, evaluation_mode="holdout").labels_count == 0
            with pytest.raises(FuseProblemError, match=r"(?i)holdout|blind") as err_exc:
                get_dashboard_errors(store=store, evaluation_mode="holdout")
            assert (err_exc.value.status_code, err_exc.value.code) == (409, "HOLDOUT_BLIND_LOCKED")

            with store.get_sqlite_session() as s:
                last_ul, last_ur, last_sc, _ = holdout_specs[-1]
                s.add(
                    Label(
                        label_set_id=ho_ls_id,
                        round_id=ho_round_id,
                        uid_l=last_ul,
                        src_l=src_name,
                        uid_r=last_ur,
                        src_r=src_name,
                        clerical_match_score=last_sc,
                        reviewer="oracle",
                        model_version="v1",
                        queue_source="holdout",
                    )
                )
                s.commit()

            con.register(
                "_direct_ho",
                pa.table(
                    {
                        "unique_id_l": [int(x[0]) for x in holdout_specs],
                        "unique_id_r": [int(x[1]) for x in holdout_specs],
                        "clerical_match_score": [float(x[2]) for x in holdout_specs],
                        "band_id": [int(x[3]) for x in holdout_specs],
                    }
                ),
            )
            active_mv = store.get_active_or_latest_model()
            assert active_mv is not None
            direct_recs, direct_m = evaluate_holdout_with_linker(
                linker, "_direct_ho", n_pop, threshold_weight=float(active_mv.threshold_weight)
            )
            con.unregister("_direct_ho")

            kpis_auto = get_dashboard_kpis(store=store)
            kpis_ho = get_dashboard_kpis(store=store, evaluation_mode="holdout")
            kpis_rid = get_dashboard_kpis(store=store, holdout_round_id=ho_round_id)
            kpis_train = get_dashboard_kpis(store=store, evaluation_mode="training")
            errs_ho = get_dashboard_errors(store=store, evaluation_mode="holdout")
            curves_ho = get_dashboard_curves(store=store, evaluation_mode="holdout")
            curves_rid = get_dashboard_curves(store=store, holdout_round_id=ho_round_id)
            report_ho = get_evaluation_report(store=store, evaluation_mode="holdout")

            assert direct_recs
            assert (kpis_auto.labels_count, kpis_ho.labels_count, kpis_rid.labels_count, kpis_ho.truth_col) == (
                len(holdout_specs),
                len(holdout_specs),
                len(holdout_specs),
                None,
            )
            assert kpis_auto.precision == pytest.approx(direct_m["precision"], abs=1e-5)
            assert kpis_auto.recall == pytest.approx(direct_m["recall"], abs=1e-5)
            assert kpis_auto.f1 == pytest.approx(direct_m["f1"], abs=1e-5)
            assert kpis_ho.f1 == pytest.approx(kpis_rid.f1, abs=1e-6)
            assert kpis_ho.recall < 0.1
            assert kpis_train.labels_count == 1
            assert kpis_train.recall == pytest.approx(1.0, abs=1e-5)

            assert errs_ho.total_errors >= 2
            assert {e.error_type for e in errs_ho.errors} == {"false_positive", "false_negative"}
            assert (len(curves_ho.precision_recall), len(curves_ho.roc)) == (len(direct_recs), len(direct_recs))
            assert (len(curves_rid.precision_recall), len(curves_rid.roc)) == (len(direct_recs), len(direct_recs))
            assert report_ho.evaluation_source == "holdout"
            assert report_ho.holdout_metrics is not None

            with pytest.raises(HTTPException) as exc_info:
                get_dashboard_kpis(store=store, holdout_round_id="nonexistent_round_id")
            assert exc_info.value.status_code == 404
        gc.collect()

    def test_multisource_holdout_linker_tf_unblocked_fn_and_scored_fallback(self, tmp_path: Path) -> None:
        proj_dir = tmp_path / "holdout_ms_fallback"
        store = ProjectStore(proj_dir)
        store.initialize_layout("Holdout Multi-Source")
        try:
            store.write_config(
                {
                    "name": "Holdout MS",
                    "link_mode": "link_only",
                    "sources": [{"name": "alpha", "truth_col": "__none__"}, {"name": "beta", "truth_col": "__none__"}],
                }
            )
            con = store.get_duckdb_cursor()
            con.execute(
                "CREATE TABLE src_alpha (unique_id VARCHAR, fn VARCHAR, sn VARCHAR); "
                "INSERT INTO src_alpha VALUES ('1', 'Alice', 'Smith'), ('2', 'Bob', 'Jones'), ('3', 'Alice', 'Brown'); "
                "CREATE TABLE src_beta (unique_id VARCHAR, fn VARCHAR, sn VARCHAR); "
                "INSERT INTO src_beta VALUES ('1', 'Zoe', 'Taylor'), ('2', 'Bob', 'Jones'), ('3', 'Alice', 'DiffLast'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES "
                "('alpha', '1', 'beta', '1', -6.0), "
                "('alpha', '1', 'alpha', '1', 9.5), "
                "('beta', '1', 'beta', '1', 9.5), "
                "('alpha', '2', 'beta', '2', 5.0), "
                "('alpha', '3', 'beta', '3', 2.0), "
                "('alpha', '3', 'alpha', '3', -9.0);"
            )
            tf_comp = _comp_as_dict(cl.ExactMatch("fn").configure(term_frequency_adjustments=True))
            sn_comp = _comp_as_dict(cl.ExactMatch("sn"))
            for lv in tf_comp["comparison_levels"]:
                if not lv.get("is_null_level"):
                    lv["m_probability"], lv["u_probability"] = (
                        (0.95, 0.01) if "ELSE" not in str(lv.get("sql_condition")) else (0.05, 0.99)
                    )
            for lv in sn_comp["comparison_levels"]:
                if not lv.get("is_null_level"):
                    lv["m_probability"], lv["u_probability"] = (
                        (0.95, 0.01) if "ELSE" not in str(lv.get("sql_condition")) else (0.05, 0.99)
                    )
            ms_settings = {
                "link_type": "link_only",
                "unique_id_column_name": "unique_id",
                "probability_two_random_records_match": 0.2,
                "blocking_rules_to_generate_predictions": ['l."sn" = r."sn"'],
                "comparisons": [tf_comp, sn_comp],
            }
            ho_ls_id = str(uuid.uuid4())
            ho_round_id = str(uuid.uuid4())
            with store.get_sqlite_session() as s:
                s.add(
                    ModelVersion(version="v1", kind="em", settings_json=ms_settings, threshold_weight=0.0, applied=True)
                )
                s.add(model_set := LabelSet(id=ho_ls_id, name="MS Holdout", kind="holdout"))
                assert model_set.id == ho_ls_id
                s.flush()
                s.add(
                    ReviewRound(
                        id=ho_round_id,
                        label_set_id=ho_ls_id,
                        model_in_version="v1",
                        status="completed",
                        record_ids_json=["alpha:::1:::beta:::1", "alpha:::2:::beta:::2", "alpha:::3:::beta:::3"],
                        metrics_delta_json={
                            "kind": "holdout_4band",
                            "cutpoints": [-4.0, 0.0, 4.0],
                            "N_h": [1000, 0, 50, 10],
                            "n_sampled": [1, 0, 1, 1],
                            "pair_band": {
                                "alpha:::1:::beta:::1": 0,
                                "alpha:::3:::beta:::3": 2,
                                "alpha:::2:::beta:::2": 3,
                            },
                        },
                    )
                )
                s.flush()
                s.add(
                    Label(
                        label_set_id=ho_ls_id,
                        round_id=ho_round_id,
                        uid_l="1",
                        src_l="beta",
                        uid_r="1",
                        src_r="alpha",
                        clerical_match_score=0.0,
                        reviewer="r1",
                        model_version="v1",
                        queue_source="holdout",
                    )
                )
                s.add(
                    Label(
                        label_set_id=ho_ls_id,
                        round_id=ho_round_id,
                        uid_l="2",
                        src_l="alpha",
                        uid_r="2",
                        src_r="beta",
                        clerical_match_score=1.0,
                        reviewer="r1",
                        model_version="v1",
                        queue_source="holdout",
                    )
                )
                s.add(
                    Label(
                        label_set_id=ho_ls_id,
                        round_id=ho_round_id,
                        uid_l="3",
                        src_l="alpha",
                        uid_r="3",
                        src_r="beta",
                        clerical_match_score=1.0,
                        reviewer="r1",
                        model_version="v1",
                        queue_source="holdout",
                    )
                )
                s.commit()

            kpis_lnk = get_dashboard_kpis(store=store, evaluation_mode="holdout")
            errs_lnk = get_dashboard_errors(store=store, evaluation_mode="holdout")
            assert (store.cache_dir / "tf_fn.parquet").is_file()
            assert kpis_lnk.recall == pytest.approx(10.0 / 60.0, abs=1e-5)
            assert any(e.error_type == "false_negative" and {e.left_id, e.right_id} == {"3"} for e in errs_lnk.errors)

            with store.get_sqlite_session() as s:
                mv_fb = s.get(ModelVersion, "v1")
                assert mv_fb is not None
                mv_fb.settings_json = {}
                for lbl in s.scalars(sa_select(Label).where(Label.round_id == ho_round_id)).all():
                    if lbl.uid_l == "1":
                        lbl.clerical_match_score = 1.0
                    elif lbl.uid_l == "3":
                        lbl.clerical_match_score = 0.0
                s.commit()
            kpis = get_dashboard_kpis(store=store, evaluation_mode="holdout")
            errs = get_dashboard_errors(store=store, evaluation_mode="holdout")
            assert kpis.precision == pytest.approx(10.0 / 60.0, abs=1e-5)
            assert kpis.recall == pytest.approx(10.0 / 1010.0, abs=1e-5)
            assert errs.total_errors == 2
        finally:
            store.close()
            gc.collect()


def _eval_ablation_arm(
    con: duckdb.DuckDBPyConnection,
    scored_files: list[Path],
    truth_view: str,
    input_tables: dict[str, str],
    cfg: dict[str, Any],
    threshold_weight: float,
    tag: str,
) -> dict[str, float]:
    pq_list = ", ".join(sql_str(p) for p in scored_files)
    s_view = f"abl_scored_{tag}"
    c_tbl = f"abl_clusters_{tag}"
    con.execute(f"CREATE OR REPLACE VIEW {s_view} AS SELECT * FROM read_parquet([{pq_list}])")
    pw = compute_pairwise_truth_metrics(
        con, scored_table=s_view, truth_table=truth_view, truth_col="cluster", threshold_weight=threshold_weight
    )
    is_lo = cfg.get("link_mode") in ("link", "link_only")
    cluster_predictions(
        con,
        scored_table=s_view,
        threshold_match_weight=threshold_weight,
        output_table=c_tbl,
        single_best_links=is_lo,
        input_tables=list(input_tables.values()),
    )
    b3 = compute_bcubed_metrics(con, clustered_table=c_tbl, truth_table=truth_view, truth_col="cluster")
    sc_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {s_view}").fetchall()}
    has_src = "source_dataset_l" in sc_cols and "source_dataset_r" in sc_cols
    ns_l = "LOWER(regexp_replace(CAST(s.source_dataset_l AS VARCHAR), '^(src_|norm_)', '', 'i'))"
    ns_r = "LOWER(regexp_replace(CAST(s.source_dataset_r AS VARCHAR), '^(src_|norm_)', '', 'i'))"
    l_cond = (
        f"{ns_l} = LOWER(l.source_dataset) AND CAST(s.unique_id_l AS VARCHAR) = l.unique_id"
        if has_src
        else "CAST(s.unique_id_l AS VARCHAR) = l.unique_id"
    )
    r_cond = (
        f"{ns_r} = LOWER(r.source_dataset) AND CAST(s.unique_id_r AS VARCHAR) = r.unique_id"
        if has_src
        else "CAST(s.unique_id_r AS VARCHAR) = r.unique_id"
    )
    brier_row = con.execute(
        f"SELECT AVG(POWER(CAST(s.match_probability AS DOUBLE) - CASE WHEN l.cluster IS NOT NULL AND l.cluster = r.cluster THEN 1.0 ELSE 0.0 END, 2)) FROM {s_view} s JOIN {truth_view} l ON {l_cond} JOIN {truth_view} r ON {r_cond}"
    ).fetchone()
    assert brier_row is not None
    assert brier_row[0] is not None
    return {
        "pw_f1": float(pw["f1"]),
        "b3_f1": float(b3["b3_f1"]),
        "pr_auc": float(pw["pr_auc"]),
        "mcc": float(pw["mcc"]),
        "brier": float(brier_row[0]),
        "threshold_weight": float(threshold_weight),
    }


def _pool_score_fingerprint(con: duckdb.DuckDBPyConnection, pool_file: Path) -> tuple[int, float]:
    row = con.execute(
        f"SELECT COUNT(*), COALESCE(SUM(CAST(match_weight AS DOUBLE)), 0.0) FROM read_parquet({sql_str(pool_file)})"
    ).fetchone()
    assert row is not None
    return int(row[0]), float(row[1])


def _pool_weight_lookup(con: duckdb.DuckDBPyConnection, pool_file: Path) -> dict[tuple[str, str], float]:
    rows = con.execute(
        f"SELECT CAST(unique_id_l AS VARCHAR), CAST(unique_id_r AS VARCHAR), CAST(match_weight AS DOUBLE) FROM read_parquet({sql_str(pool_file)})"
    ).fetchall()
    out: dict[tuple[str, str], float] = {}
    for u1, u2, w in rows:
        fw = float(w)
        out[(str(u1), str(u2))] = fw
        out[(str(u2), str(u1))] = fw
    return out


def _apply_reviewer_noise(
    store: ProjectStore,
    con: duckdb.DuckDBPyConnection,
    pool_file: Path,
    round_id: str,
    cur_thr: float,
    seed: int,
    *,
    force_flip: bool = False,
) -> tuple[int, int]:
    """Deterministically apply 10% Unsure on boundary pairs (|w - cur_thr| <= 1.5) and 5% random flips to decided round labels."""
    w_map = _pool_weight_lookup(con, pool_file)
    rng = random.Random(seed)
    n_unsure, n_flip = 0, 0
    with store.get_sqlite_session() as s:
        labels = list(
            s.scalars(sa_select(Label).where(Label.round_id == round_id).order_by(Label.uid_l, Label.uid_r)).all()
        )
        decided: list[Label] = []
        for lb in labels:
            if lb.clerical_match_score is None:
                continue
            w = w_map.get((str(lb.uid_l), str(lb.uid_r)))
            if w is not None and abs(w - cur_thr) <= 1.5 and rng.random() < 0.10:
                lb.clerical_match_score = None
                n_unsure += 1
            else:
                decided.append(lb)
                if rng.random() < 0.05:
                    lb.clerical_match_score = 0.0 if float(lb.clerical_match_score) >= 0.5 else 1.0
                    n_flip += 1
        if force_flip and n_flip == 0 and decided:
            tgt = decided[rng.randrange(len(decided))]
            tgt.clerical_match_score = 0.0 if float(tgt.clerical_match_score or 0.0) >= 0.5 else 1.0
            n_flip += 1
        s.commit()
    return n_unsure, n_flip


def _sample_pool_round_batch(
    con: duckdb.DuckDBPyConnection,
    cur_pool: Path,
    cur_thr: float,
    seed: int,
    seen_uids: list[tuple[str, str]],
    seen_pairs: list[tuple[str, str, str, str]],
) -> list[dict[str, Any]]:
    batch = sample_review_batch_cte(
        con,
        [cur_pool],
        batch_size=10,
        threshold_weight=cur_thr,
        seed=seed,
        seen_uids=seen_uids or None,
        seen_pairs=seen_pairs or None,
        mix_uncertain=0.70,
        mix_random=0.20,
        mix_suspicious=0.10,
    )
    if not seen_uids or len(batch) >= 10:
        return batch
    extra_seen = [
        *seen_pairs,
        *(
            (str(r["source_dataset"]), str(r["unique_id"]), str(r["best_candidate_src"]), str(r["best_candidate_id"]))
            for r in batch
        ),
    ]
    extra = sample_review_batch_cte(
        con,
        [cur_pool],
        batch_size=10 - len(batch),
        threshold_weight=cur_thr,
        seed=seed,
        seen_uids=None,
        seen_pairs=extra_seen or None,
        mix_uncertain=0.70,
        mix_random=0.20,
        mix_suspicious=0.10,
    )
    return [*batch, *extra]


def _ablation_seeds(preset_name: str) -> list[int]:
    if raw := os.environ.get("FUSE_ABLATION_SEEDS", "").strip():
        return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    return [42, 137] if preset_name == "historical_50k" else [42, 137, 2026]


def _fmt_mean_sd(runs: list[dict[str, float]], key: str) -> str:
    vals = [r[key] for r in runs]
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{mean:.4f}±{sd:.4f}"


def _exact_m_map(settings_json: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for comp in settings_json.get("comparisons", []):
        lvs = [lv for lv in comp.get("comparison_levels", []) if not lv.get("is_null_level")]
        if lvs:
            out[str(comp["output_column_name"])] = float(lvs[0]["m_probability"])
    return out


def _run_single_al_round(
    store: ProjectStore,
    con: duckdb.DuckDBPyConnection,
    ls_id: str,
    cur_pool: Path,
    cur_thr: float,
    arm_tag: str,
    seed: int,
    r_idx: int,
    seen_uids: list[tuple[str, str]],
    seen_pairs: list[tuple[str, str, str, str]],
    *,
    inject_noise: bool,
    force_flip: bool = False,
) -> tuple[str, float, Path, int, int] | None:
    batch = _sample_pool_round_batch(con, cur_pool, cur_thr, seed + r_idx, seen_uids, seen_pairs)
    if not batch:
        return None
    pair_ids: list[str] = []
    for rec in batch:
        sl, ul, sr, ur = (
            str(rec["source_dataset"]),
            str(rec["unique_id"]),
            str(rec["best_candidate_src"]),
            str(rec["best_candidate_id"]),
        )
        seen_uids.append((sl, ul))
        seen_pairs.append((sl, ul, sr, ur))
        pair_ids.append(f"{sl}:::{ul}:::{sr}:::{ur}")
    round_id = str(uuid.uuid4())
    with store.get_sqlite_session() as s:
        mv = s.scalar(sa_select(ModelVersion).where(ModelVersion.applied.is_(True)))
        assert mv is not None
        s.add(
            ReviewRound(
                id=round_id,
                label_set_id=ls_id,
                model_in_version=mv.version,
                record_ids_json=pair_ids,
                started_at=datetime.now(UTC),
            )
        )
        s.commit()
    assert auto_label_round(round_id, store=store).status == "ready_to_retrain"
    du, df = (
        _apply_reviewer_noise(store, con, cur_pool, round_id, cur_thr, seed=seed + r_idx * 97, force_flip=force_flip)
        if inject_noise
        else (0, 0)
    )
    run_retrain_round_job(
        _make_job_ctx(
            store,
            f"abl_{arm_tag}_{seed}_r{r_idx}",
            {"round_id": round_id, "label_set_id": ls_id, "kind": "retrain_round", "seed": seed + r_idx},
        )
    )
    with store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, round_id)
        assert rr is not None
        assert rr.model_out_version is not None
        out_ver = rr.model_out_version
        out_mv = s.get(ModelVersion, out_ver)
        assert out_mv is not None
        out_thr = float(out_mv.threshold_weight or 0.0)
        rollback_model_version(s, store, target_version=out_ver)
    nxt_pool = cur_pool.parent / f"review_pool_{out_ver}.parquet"
    assert nxt_pool.is_file(), f"Expected per-round rescored pool {nxt_pool}"
    return out_ver, out_thr, nxt_pool, du, df


def _run_five_round_pure_al_arm(
    store: ProjectStore,
    con: duckdb.DuckDBPyConnection,
    v1_pool: Path,
    arm_tag: str,
    *,
    seed: int,
    inject_noise: bool = False,
) -> tuple[str, float, dict[str, Any], int, int]:
    with store.get_sqlite_session() as s:
        rollback_model_version(s, store, target_version="v1")
        v1 = s.get(ModelVersion, "v1")
        assert v1 is not None
        cur_thr = float(v1.threshold_weight or 0.0)
        m_v1 = _exact_m_map(v1.settings_json)
    ls = create_label_set(LabelSetCreateRequest(name=f"AL_{arm_tag}_{seed}", kind="simulation"), store=store)
    seen_uids: list[tuple[str, str]] = []
    seen_pairs: list[tuple[str, str, str, str]] = []
    cur_pool = v1_pool
    prev_fp = _pool_score_fingerprint(con, cur_pool)
    rounds_run, pool_updates, tot_unsure, tot_flip = 0, 0, 0, 0
    final_ver = "v1"
    for r_idx in range(1, 6):
        res = _run_single_al_round(
            store,
            con,
            ls.id,
            cur_pool,
            cur_thr,
            arm_tag,
            seed,
            r_idx,
            seen_uids,
            seen_pairs,
            inject_noise=inject_noise,
            force_flip=inject_noise and r_idx in (3, 5) and tot_flip == 0,
        )
        if res is None:
            break
        final_ver, cur_thr, nxt_pool, du, df = res
        rounds_run += 1
        tot_unsure += du
        tot_flip += df
        nxt_fp = _pool_score_fingerprint(con, nxt_pool)
        assert nxt_fp[0] > 0
        if abs(nxt_fp[1] - prev_fp[1]) > 1e-6:
            pool_updates += 1
        prev_fp, cur_pool = nxt_fp, nxt_pool
    assert rounds_run >= 1
    with store.get_sqlite_session() as s:
        fin_mv = s.get(ModelVersion, final_ver)
        assert fin_mv is not None
        _assert_settings_clamped(fin_mv.settings_json)
        if any(abs(_exact_m_map(fin_mv.settings_json)[k] - m_v1[k]) > 1e-9 for k in m_v1):
            assert pool_updates >= 1, f"Expected rescored review pool weights to update across rounds for {arm_tag}"
        return final_ver, float(fin_mv.threshold_weight or 0.0), dict(fin_mv.settings_json), tot_unsure, tot_flip


def _setup_ablation_project(
    store: ProjectStore, proj_dir: Path, preset_name: str
) -> tuple[duckdb.DuckDBPyConnection, dict[str, Any], dict[str, str], Path, dict[str, float], dict[str, float]]:
    load_res = load_project_dataset(preset_name, store=store)
    assert load_res.preset_applied is True
    run_training_job(_make_job_ctx(store, f"abl_em_{preset_name}", {"kind": "em", "seed": 42}))
    run_predict_job(_make_job_ctx(store, f"abl_p1_{preset_name}", {"mode": "full", "score_floor": -10.0, "seed": 42}))
    con = store.get_duckdb_cursor()
    cfg = store.read_config()
    input_tables = resolve_input_tables(con, cfg)
    v1_files = sorted(proj_dir.glob("pairs/*/scored/v1/*.parquet"))
    v1_pools = sorted(proj_dir.glob("pairs/*/pool/review_pool_v1.parquet"))
    assert v1_files
    assert v1_pools
    parts = [
        f'SELECT {sql_str(s)} AS source_dataset, CAST(unique_id AS VARCHAR) AS unique_id, CAST(cluster AS VARCHAR) AS cluster FROM "src_{s}"'
        for s in load_res.sources
    ]
    con.execute(f"CREATE OR REPLACE VIEW truth_abl AS {' UNION ALL '.join(parts)}")
    with store.get_sqlite_session() as s:
        v1 = s.get(ModelVersion, "v1")
        assert v1 is not None
        v1_thr = float(v1.threshold_weight or 0.0)
        u_v1 = _exact_u_map(v1.settings_json)
    em_m = _eval_ablation_arm(con, v1_files, "truth_abl", input_tables, cfg, v1_thr, "em")
    return con, cfg, input_tables, v1_pools[0], u_v1, em_m


@pytest.mark.accuracy
class TestSixPresetActiveLearningAblation:
    @pytest.mark.parametrize(
        "preset_name",
        [
            "fake_1000",
            "febrl3",
            "febrl3_link_and_dedupe",
            "febrl4",
            "historical_50k",
            "transactions_origin_destination",
        ],
    )
    def test_five_round_pure_70_20_10_ablation_em_vs_m_only(self, tmp_path: Path, preset_name: str) -> None:
        """Phase 2 Oracle: multi-seed 5-round pure 70/20/10 AL ablation with real per-round rescored review pools (EM-only vs m-only)."""
        proj_dir = tmp_path / f"abl_{preset_name}"
        seeds = _ablation_seeds(preset_name)
        with ProjectStore.open_project(proj_dir) as store:
            con, cfg, input_tables, v1_pool, u_v1, em_m = _setup_ablation_project(store, proj_dir, preset_name)
            m_runs: list[dict[str, float]] = []
            for seed in seeds:
                m_ver, m_thr, m_settings, _, _ = _run_five_round_pure_al_arm(store, con, v1_pool, "m_only", seed=seed)
                assert _exact_u_map(m_settings) == pytest.approx(u_v1, abs=1e-12)
                run_predict_job(
                    _make_job_ctx(
                        store,
                        f"abl_pm_{preset_name}_{seed}",
                        {"mode": "full", "model_version": m_ver, "score_floor": -10.0, "seed": seed},
                    )
                )
                m_files = sorted(proj_dir.glob(f"pairs/*/scored/{m_ver}/*.parquet"))
                assert m_files
                m_runs.append(_eval_ablation_arm(con, m_files, "truth_abl", input_tables, cfg, m_thr, f"m_only_{seed}"))

            sys.stdout.write(
                f"\nABLATION (n={len(seeds)}) | {preset_name:32s} | "
                f"EM(thr={em_m['threshold_weight']:+5.1f} pwF1={em_m['pw_f1']:.4f} b3F1={em_m['b3_f1']:.4f} prAUC={em_m['pr_auc']:.4f} mcc={em_m['mcc']:.4f} brier={em_m['brier']:.4f}) | "
                f"m-only(pwF1={_fmt_mean_sd(m_runs, 'pw_f1')} b3F1={_fmt_mean_sd(m_runs, 'b3_f1')} prAUC={_fmt_mean_sd(m_runs, 'pr_auc')} mcc={_fmt_mean_sd(m_runs, 'mcc')} brier={_fmt_mean_sd(m_runs, 'brier')})\n"
            )

            for arm in [em_m, *m_runs]:
                assert 0.0 <= arm["pw_f1"] <= 1.0
                assert 0.0 <= arm["b3_f1"] <= 1.0
                assert 0.0 <= arm["pr_auc"] <= 1.0
                assert -1.0 <= arm["mcc"] <= 1.0
                assert 0.0 <= arm["brier"] <= 1.0
            assert statistics.fmean(r["b3_f1"] for r in m_runs) >= 0.85
            assert statistics.fmean(r["pw_f1"] for r in m_runs) >= 0.70
        gc.collect()

    @pytest.mark.parametrize("preset_name", ["fake_1000", "transactions_origin_destination"])
    def test_noisy_reviewer_and_unsure_stress_stability(self, tmp_path: Path, preset_name: str) -> None:
        """Verify m-only with Dirichlet shrinkage (alpha_0=20) stays stable under 10% boundary Unsure + 5% random label flips."""
        proj_dir = tmp_path / f"noisy_{preset_name}"
        with ProjectStore.open_project(proj_dir) as store:
            con, cfg, input_tables, v1_pool, u_v1, em_m = _setup_ablation_project(store, proj_dir, preset_name)
            m_ver, m_thr, m_settings, n_unsure, n_flip = _run_five_round_pure_al_arm(
                store, con, v1_pool, "noisy_m", seed=42, inject_noise=True
            )
            assert _exact_u_map(m_settings) == pytest.approx(u_v1, abs=1e-12)
            assert math.isfinite(m_thr)
            assert -15.0 <= m_thr <= 15.0
            assert n_unsure >= 1
            assert n_flip >= 1
            run_predict_job(
                _make_job_ctx(
                    store,
                    f"noisy_pm_{preset_name}",
                    {"mode": "full", "model_version": m_ver, "score_floor": -10.0, "seed": 42},
                )
            )
            m_files = sorted(proj_dir.glob(f"pairs/*/scored/{m_ver}/*.parquet"))
            assert m_files
            noisy_m = _eval_ablation_arm(con, m_files, "truth_abl", input_tables, cfg, m_thr, "noisy_m")

            sys.stdout.write(
                f"\nNOISY_AL (unsure={n_unsure}, flips={n_flip}) | {preset_name:32s} | "
                f"EM(pwF1={em_m['pw_f1']:.4f} b3F1={em_m['b3_f1']:.4f} prAUC={em_m['pr_auc']:.4f} mcc={em_m['mcc']:.4f} brier={em_m['brier']:.4f}) | "
                f"noisy-m(thr={noisy_m['threshold_weight']:+5.1f} pwF1={noisy_m['pw_f1']:.4f} b3F1={noisy_m['b3_f1']:.4f} prAUC={noisy_m['pr_auc']:.4f} mcc={noisy_m['mcc']:.4f} brier={noisy_m['brier']:.4f})\n"
            )

            assert noisy_m["b3_f1"] >= 0.85
            assert noisy_m["pw_f1"] >= em_m["pw_f1"] - 0.05
            assert noisy_m["b3_f1"] >= em_m["b3_f1"] - 0.05
        gc.collect()
