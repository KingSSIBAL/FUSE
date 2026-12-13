"""Deterministic, runtime-weighted test-file sharder for CI pytest parallelization."""

from __future__ import annotations

import argparse
from pathlib import Path

_COLD_START_TEST_REL = "tests/unit/test_core_runtime.py"
_SBOM_TEST_REL = "tests/unit/test_generate_sbom.py"
# Measured cold_start serial step (~17s) scaled for 4-worker CI xdist equivalence so Shard 1 avoids stacking with needs_node.
_COLD_START_SHARD_OVERHEAD_MS = 45_000
# Measured CI Node.js/pnpm setup overhead for test_generate_sbom.py (run 49131532270).
_NODE_SETUP_OVERHEAD_MS = 14_000

# Measured per-file pytest durations (ms) under coverage (-n auto --maxprocesses=4, excluding cold_start/contract/accuracy/lowmem).
_MEASURED_WEIGHT_MS: dict[str, int] = {
    "tests/unit/test_cluster_incremental.py": 142_064,
    "tests/integration/test_incremental_export.py": 130_320,
    "tests/unit/test_incremental_drift_online_em.py": 109_104,
    "tests/unit/test_review_active_cleanlab.py": 90_338,
    "tests/unit/test_review_holdout.py": 53_007,
    "tests/integration/test_wave3_incremental_topology.py": 44_817,
    "tests/unit/test_cr_filter_annotations.py": 40_928,
    "tests/integration/test_project_state_machine.py": 37_068,
    "tests/integration/test_stack_c_calibration_ltt.py": 35_275,
    "tests/unit/test_libraries.py": 32_145,
    "tests/unit/test_export_fd_survivorship_mi.py": 31_262,
    "tests/unit/test_cluster_runner_metrics_remediation.py": 30_838,
    "tests/unit/test_training.py": 29_504,
    "tests/unit/test_bench_10m_scale.py": 26_364,
    "tests/unit/test_training_retrain.py": 26_333,
    "tests/unit/test_cluster_metrics.py": 25_826,
    "tests/unit/test_ph_seed_and_presets.py": 25_425,
    "tests/unit/test_ingest_and_export.py": 24_290,
    "tests/integration/test_chaos_recovery.py": 24_249,
    "tests/unit/api/test_outputs.py": 23_321,
    "tests/unit/test_seed_reproducibility.py": 22_304,
    "tests/unit/test_splink_training.py": 22_259,
    "tests/unit/test_cluster_runner.py": 22_143,
    "tests/unit/test_export_mi_fd_remediation.py": 21_892,
    "tests/unit/test_cluster_correlation.py": 20_639,
    "tests/unit/api/test_dashboard.py": 19_670,
    "tests/unit/test_ci_gate_scripts.py": 18_653,
    "tests/unit/test_predict_blocking.py": 17_270,
    "tests/unit/test_org_simhash_s2br.py": 16_693,
    "tests/unit/test_bump_version_and_release.py": 15_956,
    "tests/unit/test_predict_runner.py": 15_361,
    "tests/unit/test_cluster_active_nodes.py": 14_211,
    "tests/unit/test_calibration_ltt.py": 13_915,
    "tests/integration/test_wave3_stack_c_wiring.py": 13_694,
    "tests/unit/test_normalize.py": 11_288,
    "tests/unit/test_property_invariants.py": 11_245,
    "tests/integration/test_accuracy_baselines.py": 11_084,
    "tests/unit/api/test_projects.py": 11_022,
    "tests/unit/api/test_review.py": 10_498,
    "tests/unit/test_predict_scoring.py": 9_609,
    "tests/unit/test_metablocking_oasis_api.py": 9_051,
    "tests/unit/api/test_predict.py": 9_022,
    "tests/unit/test_matching_rules.py": 9_016,
    "tests/unit/test_generate_sbom.py": 8_851,
    "tests/unit/test_cluster_hairball_types.py": 8_648,
    "tests/integration/test_storage_migrations_v1.py": 8_573,
    "tests/unit/test_holdout_oasis_sampling.py": 8_569,
    "tests/unit/test_storage.py": 8_410,
    "tests/integration/test_stack_f_survivorship_mi_export.py": 8_376,
    "tests/unit/test_dashboard_metrics.py": 8_304,
    "tests/unit/test_review_queue.py": 8_257,
    "tests/integration/test_stack_de_tombstones_drift.py": 8_197,
    "tests/unit/test_splink_and_hygiene.py": 8_064,
    "tests/unit/test_profile.py": 7_964,
    "tests/unit/test_storage_hydration.py": 7_919,
    "tests/unit/test_blocking_metablocking.py": 7_219,
    "tests/unit/test_splink_predict_tf.py": 7_046,
    "tests/unit/test_review_labels.py": 6_950,
    "tests/integration/test_training_review_flow.py": 6_949,
    "tests/unit/test_review_slt.py": 6_695,
    "tests/unit/test_splink_settings.py": 6_560,
    "tests/unit/api/test_charts.py": 6_435,
    "tests/unit/api/test_ingest.py": 5_848,
    "tests/unit/test_api_deps_and_unicode.py": 5_834,
    "tests/unit/test_mutation_fork.py": 5_758,
    "tests/unit/test_splink_slt.py": 5_656,
    "tests/unit/test_blocking_skew_and_cache.py": 5_551,
    "tests/integration/test_training_predict_flow.py": 5_434,
    "tests/unit/test_normalize_rare_token_idf.py": 5_072,
    "tests/unit/api/test_review_labels.py": 4_850,
    "tests/unit/test_cluster_ktruss_confidence.py": 4_764,
    "tests/unit/test_blocking_rules.py": 4_372,
    "tests/integration/test_lowmem_scale.py": 4_299,
    "tests/integration/test_reopen_recovery.py": 3_967,
    "tests/integration/test_multi_source_link_and_dedupe.py": 3_935,
    "tests/integration/test_ingest_profile_flow.py": 3_920,
    "tests/unit/test_guards_and_schemas.py": 3_468,
    "tests/unit/test_sbl_remediation.py": 3_195,
    "tests/unit/test_storage_resilience.py": 3_154,
    "tests/integration/test_wave3_oasis_live.py": 2_582,
    "tests/unit/test_security_hardening_scripts.py": 2_277,
    "tests/unit/api/test_blocking_and_comparisons.py": 2_170,
    "tests/unit/test_cluster_sbl.py": 1_994,
    "tests/unit/test_jobs_lifecycle.py": 1_811,
    "tests/unit/api/test_normalize_and_libraries.py": 1_747,
    "tests/unit/test_jobs.py": 1_636,
    "tests/unit/test_export_security.py": 1_629,
    "tests/unit/test_observability.py": 1_524,
    "tests/unit/test_core_runtime.py": 1_489,
    "tests/unit/api/test_profile.py": 1_466,
    "tests/unit/test_jobs_recovery.py": 1_465,
    "tests/unit/test_sqlutil.py": 1_052,
    "tests/unit/test_winget_manifest.py": 943,
    "tests/unit/api/test_system.py": 755,
    "tests/unit/api/test_training.py": 754,
    "tests/integration/test_metablocking_oasis_flow.py": 747,
    "tests/unit/test_outputs_clusters_topology_guard.py": 712,
    "tests/unit/test_comparisons.py": 643,
    "tests/unit/test_evaluation_truth_ht.py": 464,
    "tests/unit/test_verify_math_formal_smoke.py": 377,
    "tests/unit/test_survey_ci.py": 261,
    "tests/unit/test_correlation_remediation.py": 247,
    "tests/unit/test_cluster_truth_resolution.py": 221,
    "tests/unit/test_governor_and_schemas.py": 95,
    "tests/unit/test_bayes_factor_monotonicity.py": 20,
}


def collect_test_files(engine_root: Path, subdirs: tuple[str, ...] = ("tests/unit", "tests/integration")) -> list[Path]:
    """Return sorted relative paths (POSIX) of all ``test_*.py`` files under ``subdirs``."""
    files: list[Path] = []
    for sub in subdirs:
        base = engine_root / sub
        if not base.is_dir():
            continue
        files.extend(p.relative_to(engine_root) for p in base.rglob("test_*.py") if p.is_file())
    return sorted(set(files), key=lambda p: p.as_posix())


def file_weight_ms(engine_root: Path, rel_path: Path) -> int:
    """Return measured CI duration (ms) plus setup overhead, or file byte size for unlisted files."""
    posix = rel_path.as_posix()
    base = _MEASURED_WEIGHT_MS.get(posix)
    if base is None:
        return (engine_root / rel_path).stat().st_size
    return base + (_NODE_SETUP_OVERHEAD_MS if posix == _SBOM_TEST_REL else 0)


def partition_shards(engine_root: Path, files: list[Path], total_shards: int) -> list[list[str]]:
    """Partition ``files`` into ``total_shards`` weighted, deterministic buckets (LPT)."""
    if total_shards < 1:
        raise ValueError(f"total_shards must be >= 1, got {total_shards}")
    weighted = [(path.as_posix(), file_weight_ms(engine_root, path)) for path in files]
    weighted.sort(key=lambda item: (-item[1], item[0]))

    loads = [0] * total_shards
    if total_shards > 1 and any(posix == _COLD_START_TEST_REL for posix, _ in weighted):
        loads[0] = _COLD_START_SHARD_OVERHEAD_MS
    buckets: list[list[str]] = [[] for _ in range(total_shards)]
    for rel_posix, weight in weighted:
        target_idx = min(range(total_shards), key=lambda i: (loads[i], i))
        buckets[target_idx].append(rel_posix)
        loads[target_idx] += weight
    for bucket in buckets:
        bucket.sort()
    return buckets


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint printing space-separated POSIX test paths for a 1-based shard index."""
    parser = argparse.ArgumentParser(description="Select a deterministic pytest file shard.")
    parser.add_argument("--root", type=Path, default=Path("engine"), help="Engine root directory")
    parser.add_argument("--shard", type=int, required=True, help="1-based shard index (1..total)")
    parser.add_argument("--total", type=int, default=4, help="Total number of shards")
    args = parser.parse_args(argv)

    if args.shard < 1 or args.shard > args.total:
        raise SystemExit(f"--shard must be in 1..{args.total}, got {args.shard}")

    files = collect_test_files(args.root)
    buckets = partition_shards(args.root, files, args.total)
    print(" ".join(buckets[args.shard - 1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
