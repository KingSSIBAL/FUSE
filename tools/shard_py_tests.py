"""Deterministic, runtime-weighted test-file sharder for CI pytest parallelization."""

from __future__ import annotations

import argparse
from pathlib import Path

_COLD_START_TEST_REL = "tests/unit/test_core_runtime.py"
_SBOM_TEST_REL = "tests/unit/test_generate_sbom.py"
# Measured cold_start serial step (~16-17s) scaled for 4-worker CI xdist equivalence so Shard 1 avoids stacking with needs_node.
_COLD_START_SHARD_OVERHEAD_MS = 45_000
# Measured CI Node.js/pnpm setup overhead (16s serial on run 49134176637) scaled to 4-worker CI xdist equivalence.
_NODE_SETUP_OVERHEAD_MS = 42_000

# Measured per-file pytest durations (ms) under CI=true / HYPOTHESIS_PROFILE=ci coverage (-n auto --maxprocesses=4, excluding cold_start/contract/accuracy/lowmem).
_MEASURED_WEIGHT_MS: dict[str, int] = {
    "tests/unit/test_cluster_incremental.py": 147_979,
    "tests/integration/test_incremental_export.py": 123_072,
    "tests/integration/test_project_state_machine.py": 107_238,
    "tests/unit/test_incremental_drift_online_em.py": 94_949,
    "tests/unit/test_ingest_and_export.py": 78_176,
    "tests/unit/test_review_active_cleanlab.py": 66_937,
    "tests/unit/test_review_holdout.py": 61_615,
    "tests/unit/test_predict_blocking.py": 57_311,
    "tests/unit/test_cr_filter_annotations.py": 38_832,
    "tests/integration/test_stack_c_calibration_ltt.py": 32_391,
    "tests/unit/test_libraries.py": 32_240,
    "tests/unit/test_training.py": 31_939,
    "tests/integration/test_wave3_incremental_topology.py": 29_133,
    "tests/unit/test_cluster_metrics.py": 28_393,
    "tests/unit/test_export_fd_survivorship_mi.py": 26_788,
    "tests/unit/test_ph_seed_and_presets.py": 26_079,
    "tests/unit/api/test_outputs.py": 26_062,
    "tests/unit/test_bench_10m_scale.py": 25_715,
    "tests/unit/test_cluster_runner_metrics_remediation.py": 25_461,
    "tests/unit/test_seed_reproducibility.py": 25_208,
    "tests/unit/test_mutation_fork.py": 25_000,  # POSIX os.fork() floor (3_700 ms active + 7_955 ms wall measured on Windows)
    "tests/unit/test_export_mi_fd_remediation.py": 23_194,
    "tests/unit/test_training_retrain.py": 23_027,
    "tests/integration/test_chaos_recovery.py": 22_633,
    "tests/unit/test_splink_training.py": 20_814,
    "tests/unit/test_cluster_correlation.py": 19_987,
    "tests/unit/test_org_simhash_s2br.py": 19_685,
    "tests/unit/api/test_dashboard.py": 18_468,
    "tests/unit/test_cluster_runner.py": 18_323,
    "tests/unit/test_predict_scoring.py": 16_875,
    "tests/unit/test_calibration_ltt.py": 15_737,
    "tests/unit/test_bump_version_and_release.py": 15_499,
    "tests/unit/test_predict_runner.py": 15_498,
    "tests/unit/test_ci_gate_scripts.py": 13_677,
    "tests/unit/test_cr_schemata.py": 13_110,
    "tests/unit/test_cluster_active_nodes.py": 12_747,
    "tests/integration/test_wave3_stack_c_wiring.py": 12_397,
    "tests/unit/test_property_invariants.py": 11_478,
    "tests/unit/api/test_projects.py": 11_200,
    "tests/unit/test_normalize.py": 11_188,
    "tests/unit/api/test_predict.py": 10_160,
    "tests/integration/test_accuracy_baselines.py": 10_154,
    "tests/unit/api/test_review.py": 9_671,
    "tests/unit/test_metablocking_oasis_api.py": 8_590,
    "tests/unit/test_matching_rules.py": 8_528,
    "tests/unit/test_review_queue.py": 8_459,
    "tests/unit/test_dashboard_metrics.py": 8_298,
    "tests/unit/test_cluster_hairball_types.py": 8_220,
    "tests/unit/test_blocking_metablocking.py": 8_164,
    "tests/unit/test_review_slt.py": 7_897,
    "tests/unit/test_splink_and_hygiene.py": 7_887,
    "tests/unit/test_storage_hydration.py": 7_692,
    "tests/unit/test_review_labels.py": 7_661,
    "tests/unit/test_profile.py": 7_376,
    "tests/unit/test_storage.py": 7_328,
    "tests/integration/test_storage_migrations_v1.py": 7_223,
    "tests/unit/test_holdout_oasis_sampling.py": 7_029,
    "tests/unit/test_splink_predict_tf.py": 6_784,
    "tests/unit/test_generate_sbom.py": 6_605,
    "tests/unit/test_splink_settings.py": 6_463,
    "tests/integration/test_training_review_flow.py": 6_357,
    "tests/unit/api/test_charts.py": 6_162,
    "tests/unit/test_api_deps_and_unicode.py": 5_646,
    "tests/integration/test_training_predict_flow.py": 5_607,
    "tests/unit/test_sbl_remediation.py": 5_380,
    "tests/unit/test_cluster_ktruss_confidence.py": 5_291,
    "tests/unit/test_splink_slt.py": 5_281,
    "tests/unit/api/test_ingest.py": 5_274,
    "tests/unit/test_blocking_skew_and_cache.py": 5_216,
    "tests/integration/test_stack_de_tombstones_drift.py": 5_003,
    "tests/unit/test_normalize_rare_token_idf.py": 4_985,
    "tests/integration/test_lowmem_scale.py": 4_672,
    "tests/unit/api/test_review_labels.py": 4_653,
    "tests/integration/test_stack_f_survivorship_mi_export.py": 4_452,
    "tests/unit/test_blocking_rules.py": 4_343,
    "tests/integration/test_ingest_profile_flow.py": 4_200,
    "tests/integration/test_reopen_recovery.py": 3_891,
    "tests/unit/test_storage_resilience.py": 3_463,
    "tests/unit/test_guards_and_schemas.py": 3_148,
    "tests/integration/test_multi_source_link_and_dedupe.py": 2_759,
    "tests/unit/test_security_hardening_scripts.py": 2_388,
    "tests/unit/api/test_blocking_and_comparisons.py": 1_938,
    "tests/unit/test_cluster_sbl.py": 1_857,
    "tests/unit/test_jobs_lifecycle.py": 1_646,
    "tests/unit/api/test_profile.py": 1_627,
    "tests/unit/test_export_security.py": 1_623,
    "tests/unit/test_jobs.py": 1_554,
    "tests/integration/test_wave3_oasis_live.py": 1_517,
    "tests/unit/test_jobs_recovery.py": 1_451,
    "tests/unit/test_core_runtime.py": 1_439,
    "tests/unit/test_observability.py": 1_334,
    "tests/unit/api/test_normalize_and_libraries.py": 1_331,
    "tests/unit/test_sqlutil.py": 878,
    "tests/unit/test_outputs_clusters_topology_guard.py": 863,
    "tests/integration/test_metablocking_oasis_flow.py": 817,
    "tests/unit/test_winget_manifest.py": 799,
    "tests/unit/api/test_system.py": 731,
    "tests/unit/api/test_training.py": 721,
    "tests/unit/test_comparisons.py": 648,
    "tests/unit/test_evaluation_truth_ht.py": 451,
    "tests/unit/test_verify_math_formal_smoke.py": 346,
    "tests/unit/test_survey_ci.py": 276,
    "tests/unit/test_correlation_remediation.py": 242,
    "tests/unit/test_cluster_truth_resolution.py": 222,
    "tests/unit/test_governor_and_schemas.py": 74,
    "tests/unit/test_bayes_factor_monotonicity.py": 17,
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
