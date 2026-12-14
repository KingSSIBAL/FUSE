"""Standalone deterministic R=10,000 Monte Carlo verification suite for FUSE math modules.

Runs directly against shipping ``fused_engine`` functions (pure Python stdlib + DuckDB,
zero pandas/numpy) with deterministic per-replication seeding so parallel execution via
``ProcessPoolExecutor`` produces bit-for-bit identical output regardless of worker count.

Usage:
    uv run --directory engine python ../tools/verify_math_mc.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

DEFAULT_REPS = 10_000
DEFAULT_CHUNKS = 40
SEED_BASE = 20260700
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT_DIR / "docs" / "perf" / "math_mc_10k.json"
VERIFIED_MC_SOURCES: tuple[str, ...] = (
    "engine/src/fused_engine/api/routers/dashboard_stats/__init__.py",
    "engine/src/fused_engine/api/routers/dashboard_stats/survey_ci.py",
    "engine/src/fused_engine/cluster/incremental_drift.py",
    "engine/src/fused_engine/cluster/incremental_persist/telemetry.py",
    "engine/src/fused_engine/export/imputation.py",
    "engine/src/fused_engine/normalize/org_signature.py",
    "engine/src/fused_engine/review/calibration.py",
    "engine/src/fused_engine/review/oasis.py",
    "engine/src/fused_engine/splink_layer/em/estimation.py",
    "tools/verify_math_mc.py",
)


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _collect_source_hashes() -> dict[str, str]:
    return {rel: _sha256_lf(ROOT_DIR / rel) for rel in VERIFIED_MC_SOURCES}


def _git_commit_for_sources() -> str:
    git_bin = shutil.which("git")
    if git_bin is None:
        return "unknown"
    for cmd in (
        [git_bin, "-C", str(ROOT_DIR), "log", "-n", "1", "--format=%H", "--", *VERIFIED_MC_SOURCES],
        [git_bin, "-C", str(ROOT_DIR), "rev-parse", "HEAD"],
    ):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5)  # noqa: S603
        except (OSError, subprocess.SubprocessError):
            continue
        sha = proc.stdout.strip()
        if proc.returncode == 0 and len(sha) == 40:
            return sha
    return "unknown"


def _make_chunks(total: int, n_chunks: int) -> list[tuple[int, int]]:
    k = max(1, min(total, n_chunks))
    base, rem = divmod(total, k)
    chunks: list[tuple[int, int]] = []
    start = 0
    for i in range(k):
        end = start + base + (1 if i < rem else 0)
        chunks.append((start, end))
        start = end
    return chunks


def _run_chunks(
    pool: concurrent.futures.ProcessPoolExecutor | None,
    fn: Callable[[tuple[int, int, int]], Any],
    reps: int,
    seed_offset: int,
    n_chunks: int = DEFAULT_CHUNKS,
) -> list[Any]:
    tasks = [(s, e, seed_offset) for s, e in _make_chunks(reps, n_chunks)]
    if pool is None or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    return list(pool.map(fn, tasks))


def _mean_se(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    mean = math.fsum(values) / n
    if n < 2:
        return mean, 0.0
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var / n)


def _prop_se(p: float, n: int) -> float:
    return math.sqrt(max(0.0, p * (1.0 - p)) / max(1, n))


def _weighted_draw_indices(rng: random.Random, cdf: Sequence[float], m: int) -> list[int]:
    total = cdf[-1]
    hi_init = len(cdf) - 1
    out: list[int] = []
    for _ in range(m):
        u = rng.random() * total
        lo, hi = 0, hi_init
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        out.append(lo)
    return out


# ---------------------------------------------------------------------------
# Suite 1: Stratified HT + Woodruff FPC + Korn-Graubard + Wendell-Schmee
# ---------------------------------------------------------------------------


def _ht_point_estimates(
    rows: Sequence[dict[str, Any]], pops: Sequence[float], threshold_w: float
) -> tuple[float, float, float]:
    from fused_engine.api.routers.dashboard_stats.survey_ci import _ht_confusion_totals, _tally_ht_band_confusion

    counts = _tally_ht_band_confusion(rows, threshold_w)
    pop_map = {i: float(v) for i, v in enumerate(pops)}
    tp, fp, fn, _ = _ht_confusion_totals(pop_map, counts)
    prec = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0.0 else 0.0
    return f1, prec, rec


def _build_band_rows(band_id: int, n_pos: int, n_neg: int, weight: float) -> list[dict[str, Any]]:
    pos = {"band_id": band_id, "clerical_match_score": 1.0, "match_weight": weight, "found_by_blocking_rules": True}
    neg = {"band_id": band_id, "clerical_match_score": 0.0, "match_weight": weight, "found_by_blocking_rules": True}
    return [pos] * n_pos + [neg] * n_neg


def _ci_covers(bounds: tuple[float, ...] | None, truth: float) -> int:
    return 1 if (bounds is not None and bounds[0] <= truth <= bounds[1]) else 0


def _suite1_dense_and_rare(
    rng: random.Random,
    d_bands: tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]],
    r_bands: tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]],
) -> tuple[tuple[int, int, int], tuple[float, float, float], tuple[int, int], int, tuple[float, float]]:
    from fused_engine.api.routers.dashboard_stats import compute_ht_f1_ci95_bounds, compute_ht_precision_recall_ci95

    d_pops = [1000.0, 400.0, 400.0]
    s_d = rng.sample(d_bands[0], 40) + rng.sample(d_bands[1], 40) + rng.sample(d_bands[2], 40)
    _, b_f1 = compute_ht_f1_ci95_bounds(s_d, d_pops, 0.0)
    b_p, b_r = compute_ht_precision_recall_ci95(s_d, d_pops, 0.0)
    d_hits = (_ci_covers(b_f1, 680.0 / 820.0), _ci_covers(b_p, 340.0 / 400.0), _ci_covers(b_r, 340.0 / 420.0))
    d_est = _ht_point_estimates(s_d, d_pops, 0.0)

    r_pops = [10_000.0, 200.0, 200.0]
    sb0 = rng.sample(r_bands[0], 50)
    is_zero_b0 = 1 if all(row["clerical_match_score"] == 0.0 for row in sb0) else 0
    s_r = sb0 + rng.sample(r_bands[1], 40) + rng.sample(r_bands[2], 40)
    _, rb_f1 = compute_ht_f1_ci95_bounds(s_r, r_pops, 0.0)
    _, rb_r = compute_ht_precision_recall_ci95(s_r, r_pops, 0.0)
    r_hits = (_ci_covers(rb_f1, 360.0 / 410.0), _ci_covers(rb_r, 180.0 / 210.0))
    rf1, _, rrec = _ht_point_estimates(s_r, r_pops, 0.0)
    return d_hits, d_est, r_hits, is_zero_b0, (rf1, rrec)


def _worker_suite1(args: tuple[int, int, int]) -> dict[str, Any]:
    from fused_engine.api.routers.dashboard_stats import compute_ht_precision_recall_ci95
    from fused_engine.api.routers.dashboard_stats.survey_ci import _korn_graubard_ci95

    start, end, seed_base = args
    d_bands = (
        _build_band_rows(0, 20, 980, -5.0),
        _build_band_rows(1, 60, 340, -1.0),
        _build_band_rows(2, 340, 60, 5.0),
    )
    r_bands = (
        _build_band_rows(0, 10, 9990, -6.0),
        _build_band_rows(1, 20, 180, -1.0),
        _build_band_rows(2, 180, 20, 5.0),
    )
    z_pop = _build_band_rows(0, 310, 90, 4.0)
    nc_sigma = math.sqrt(0.25 / 1e11)

    d_cov, r_cov = [0, 0, 0], [0, 0]
    r_zero_b0 = z_cov = z_zero_fp = nc_cov = 0
    d_ests: list[tuple[float, float, float]] = []
    r_ests: list[tuple[float, float]] = []
    z_ests: list[float] = []
    nc_ests: list[float] = []

    for idx in range(start, end):
        rng = random.Random(seed_base + idx)
        dh, de, rh, zb0, re_v = _suite1_dense_and_rare(rng, d_bands, r_bands)
        for i in range(3):
            d_cov[i] += dh[i]
        d_ests.append(de)
        r_cov[0] += rh[0]
        r_cov[1] += rh[1]
        r_zero_b0 += zb0
        r_ests.append(re_v)

        s_z = rng.sample(z_pop, 10)
        z_zero_fp += int(all(row["clerical_match_score"] == 1.0 for row in s_z))
        zb_p, _ = compute_ht_precision_recall_ci95(s_z, [400.0], 0.0)
        z_cov += _ci_covers(zb_p, 310.0 / 400.0)
        z_ests.append(sum(1 for row in s_z if row["clerical_match_score"] == 1.0) / 10.0)

        p_hat = rng.gauss(0.5, nc_sigma)
        kg = _korn_graubard_ci95(p_hat, p_hat * (1.0 - p_hat) / 1e11, 10**8, 4)
        nc_cov += _ci_covers(kg, 0.5)
        nc_ests.append(p_hat)

    return {
        "d_cov": d_cov,
        "d_ests": d_ests,
        "r_cov": r_cov,
        "r_zero_b0": r_zero_b0,
        "r_ests": r_ests,
        "z_cov": z_cov,
        "z_zero_fp": z_zero_fp,
        "z_ests": z_ests,
        "nc_cov": nc_cov,
        "nc_ests": nc_ests,
    }


def _run_suite1(pool: concurrent.futures.ProcessPoolExecutor | None, reps: int) -> dict[str, Any]:
    parts = _run_chunks(pool, _worker_suite1, reps, SEED_BASE + 100_000)
    d_ests = [x for p in parts for x in p["d_ests"]]
    r_ests = [x for p in parts for x in p["r_ests"]]
    z_ests = [x for p in parts for x in p["z_ests"]]
    nc_ests = [x for p in parts for x in p["nc_ests"]]

    d_f1_cov = sum(p["d_cov"][0] for p in parts) / reps
    d_p_cov = sum(p["d_cov"][1] for p in parts) / reps
    d_r_cov = sum(p["d_cov"][2] for p in parts) / reps
    d_f1_m, d_f1_se = _mean_se([x[0] for x in d_ests])
    d_p_m, d_p_se = _mean_se([x[1] for x in d_ests])
    d_r_m, d_r_se = _mean_se([x[2] for x in d_ests])

    r_f1_cov = sum(p["r_cov"][0] for p in parts) / reps
    r_rec_cov = sum(p["r_cov"][1] for p in parts) / reps
    r_f1_m, r_f1_se = _mean_se([x[0] for x in r_ests])
    r_rec_m, r_rec_se = _mean_se([x[1] for x in r_ests])

    z_cov = sum(p["z_cov"] for p in parts) / reps
    z_m, z_se = _mean_se(z_ests)
    nc_cov = sum(p["nc_cov"] for p in parts) / reps
    nc_m, nc_se = _mean_se(nc_ests)

    coverages = [d_f1_cov, d_p_cov, d_r_cov, r_f1_cov, r_rec_cov, z_cov, nc_cov]
    passed = all(c >= 0.94 for c in coverages)
    return {
        "passed": passed,
        "replications": reps,
        "dense_3band": {
            "f1_cov95": round(d_f1_cov, 5),
            "precision_cov95": round(d_p_cov, 5),
            "recall_cov95": round(d_r_cov, 5),
            "f1_bias": round(d_f1_m - (680.0 / 820.0), 6),
            "f1_mc_se": round(d_f1_se, 6),
            "precision_bias": round(d_p_m - 0.85, 6),
            "precision_mc_se": round(d_p_se, 6),
            "recall_bias": round(d_r_m - (340.0 / 420.0), 6),
            "recall_mc_se": round(d_r_se, 6),
        },
        "rare_band0_zero_hit": {
            "f1_cov95": round(r_f1_cov, 5),
            "recall_cov95": round(r_rec_cov, 5),
            "zero_hit_band0_rate": round(sum(p["r_zero_b0"] for p in parts) / reps, 5),
            "f1_bias": round(r_f1_m - (360.0 / 410.0), 6),
            "f1_mc_se": round(r_f1_se, 6),
            "recall_bias": round(r_rec_m - (180.0 / 210.0), 6),
            "recall_mc_se": round(r_rec_se, 6),
        },
        "zero_fp_precision_boundary": {
            "precision_cov95": round(z_cov, 5),
            "zero_fp_rate": round(sum(p["z_zero_fp"] for p in parts) / reps, 5),
            "precision_bias": round(z_m - 0.775, 6),
            "precision_mc_se": round(z_se, 6),
        },
        "near_census_neff_1e11": {"cov95": round(nc_cov, 5), "bias": round(nc_m - 0.5, 10), "mc_se": round(nc_se, 10)},
    }


# ---------------------------------------------------------------------------
# Suite 2: OASIS Active Inference across imbalanced prevalences (1%, 10%, 50%)
# ---------------------------------------------------------------------------


def _build_oasis_population(prev_tag: str) -> tuple[list[float], list[int]]:
    if prev_tag == "1pct":
        probs = [0.85] * 8 + [0.35] * 2 + [0.65] * 10 + [0.40] * 30 + [0.004] * 950
        ys = [1] * 10 + [0] * 990
        return probs, ys
    if prev_tag == "10pct":
        probs = [0.88] * 80 + [0.35] * 20 + [0.65] * 30 + [0.40] * 70 + [0.015] * 800
        ys = [1] * 100 + [0] * 900
        return probs, ys
    probs = [0.90] * 420 + [0.38] * 80 + [0.62] * 80 + [0.05] * 420
    ys = [1] * 500 + [0] * 500
    return probs, ys


def _oasis_single_draw_stats(
    pop_probs: Sequence[float], pop_ys: Sequence[int], idx_o: Sequence[int], q_oasis: Sequence[float], true_tp: float
) -> tuple[float, float, float, int]:
    from fused_engine.review.oasis import estimate_active_inference_metrics

    m = len(idx_o)
    ys_o = [pop_ys[i] for i in idx_o]
    qs_o = [q_oasis[i] for i in idx_o]
    res = estimate_active_inference_metrics(pop_probs, idx_o, ys_o, qs_o, threshold_p=0.5)
    # Exact Hansen-Hurwitz sample variance for TP difference estimator
    n_pop = len(pop_probs)
    base_tp = math.fsum(p for p in pop_probs if p >= 0.5)
    terms = [base_tp + ((pop_ys[i] - pop_probs[i]) / q_oasis[i] if pop_probs[i] >= 0.5 else 0.0) for i in idx_o]
    mean_t = math.fsum(terms) / m
    var_t = math.fsum((t - mean_t) ** 2 for t in terms) / (m * (m - 1))
    hw = 1.959963984540054 * math.sqrt(max(0.0, var_t))
    _ = n_pop
    covered = 1 if (mean_t - hw <= true_tp <= mean_t + hw) else 0
    return res["tp"], res["fn"], res["f1"], covered


def _worker_suite2(args: tuple[int, int, int]) -> dict[str, Any]:
    from fused_engine.review.oasis import compute_oasis_f1_propensities, estimate_active_inference_metrics

    start, end, seed_base = args
    m_samp = 80
    out: dict[str, Any] = {}
    for s_idx, tag in enumerate(("1pct", "10pct", "50pct")):
        probs, ys = _build_oasis_population(tag)
        n_pop = len(probs)
        true_tp = float(sum(1 for p, y in zip(probs, ys, strict=True) if p >= 0.5 and y == 1))
        q_oasis = compute_oasis_f1_propensities(probs, threshold_p=0.5, exploration_floor=0.15)
        q_unif = [1.0 / n_pop] * n_pop
        cdf: list[float] = []
        acc = 0.0
        for q in q_oasis:
            acc += q
            cdf.append(acc)

        tp_o, fn_o, f1_o, f1_s = [], [], [], []
        tp_cov = 0
        for idx in range(start, end):
            rng = random.Random(seed_base + s_idx * 50_000 + idx)
            idx_o = _weighted_draw_indices(rng, cdf, m_samp)
            tp_v, fn_v, f1_v, cov_v = _oasis_single_draw_stats(probs, ys, idx_o, q_oasis, true_tp)
            tp_o.append(tp_v)
            fn_o.append(fn_v)
            f1_o.append(f1_v)
            tp_cov += cov_v

            idx_s = [rng.randrange(n_pop) for _ in range(m_samp)]
            res_s = estimate_active_inference_metrics(
                probs, idx_s, [ys[i] for i in idx_s], [q_unif[i] for i in idx_s], threshold_p=0.5
            )
            f1_s.append(res_s["f1"])
        out[tag] = {"tp_o": tp_o, "fn_o": fn_o, "f1_o": f1_o, "f1_s": f1_s, "tp_cov": tp_cov}
    return out


def _run_suite2(pool: concurrent.futures.ProcessPoolExecutor | None, reps: int) -> dict[str, Any]:
    parts = _run_chunks(pool, _worker_suite2, reps, SEED_BASE + 200_000)
    scenarios: dict[str, Any] = {}
    all_ok = True
    for tag in ("1pct", "10pct", "50pct"):
        probs, ys = _build_oasis_population(tag)
        true_tp = float(sum(1 for p, y in zip(probs, ys, strict=True) if p >= 0.5 and y == 1))
        true_fn = float(sum(1 for p, y in zip(probs, ys, strict=True) if p < 0.5 and y == 1))
        tp_o = [v for p in parts for v in p[tag]["tp_o"]]
        fn_o = [v for p in parts for v in p[tag]["fn_o"]]
        f1_o = [v for p in parts for v in p[tag]["f1_o"]]
        f1_s = [v for p in parts for v in p[tag]["f1_s"]]
        tp_cov = sum(p[tag]["tp_cov"] for p in parts) / reps

        m_tp, se_tp = _mean_se(tp_o)
        m_fn, se_fn = _mean_se(fn_o)
        m_f1_o, _ = _mean_se(f1_o)
        m_f1_s, _ = _mean_se(f1_s)
        var_o = math.fsum((v - m_f1_o) ** 2 for v in f1_o) / (reps - 1)
        var_s = math.fsum((v - m_f1_s) ** 2 for v in f1_s) / (reps - 1)
        vrr = var_s / max(var_o, 1e-18)
        ok = abs(m_tp - true_tp) <= 3.0 * se_tp and abs(m_fn - true_fn) <= 3.0 * se_fn and vrr > 1.0
        all_ok = all_ok and ok
        scenarios[tag] = {
            "passed": ok,
            "true_tp": true_tp,
            "tp_bias": round(m_tp - true_tp, 5),
            "tp_mc_se": round(se_tp, 5),
            "true_fn": true_fn,
            "fn_bias": round(m_fn - true_fn, 5),
            "fn_mc_se": round(se_fn, 5),
            "tp_ci95_cov": round(tp_cov, 5),
            "f1_var_oasis": round(var_o, 8),
            "f1_var_srs": round(var_s, 8),
            "variance_reduction_ratio": round(vrr, 4),
        }
    return {"passed": all_ok, "replications": reps, "scenarios": scenarios}


# ---------------------------------------------------------------------------
# Suite 3: LTT 3-Zone FWER (Waudby-Smith & Ramdas weighted + unweighted + power)
# ---------------------------------------------------------------------------


def _draw_ltt_case(rng: random.Random, case: str) -> tuple[list[float], list[int], list[float] | None, float | None]:
    if case == "rare_heavy_100":
        ps, ys, ws = [0.05] * 100, [0] * 100, [100.0] * 100
        for _ in range(100):
            ps.append(0.95)
            if rng.random() < 0.005:
                ws.append(100.0)
                ys.append(0)
            else:
                ws.append(1.0 if rng.random() < 0.5 else 1.01)
                ys.append(1)
        return ps, ys, ws, 100.0
    if case == "hetero_boundary_20":
        ps, ys, ws = [0.05] * 120, [0] * 120, [20.0] * 120
        for _ in range(200):
            ps.append(0.95)
            w = 20.0 if rng.random() < 0.5 else 1.0
            err = 1 if (w == 20.0 and rng.random() < 0.0525) else 0
            ws.append(w)
            ys.append(1 - err)
        return ps, ys, ws, 20.0
    if case == "unweighted_boundary":
        ps = [0.05] * 150 + [0.95] * 150
        ys = [1 if rng.random() < 0.05 else 0 for _ in range(150)] + [
            0 if rng.random() < 0.05 else 1 for _ in range(150)
        ]
        return ps, ys, None, None
    ps = [0.05] * 260 + [0.95] * 260
    ys = [0] * 260 + [1] * 260
    ws = [1.0 if rng.random() < 0.5 else 2.0 for _ in range(520)]
    return ps, ys, ws, 2.0


def _worker_suite3(args: tuple[int, int, int]) -> dict[str, int]:
    from fused_engine.review.calibration import certify_ltt_3zone_thresholds

    start, end, seed_base = args
    cases = ("rare_heavy_100", "hetero_boundary_20", "unweighted_boundary", "clean_power")
    hits = dict.fromkeys(cases, 0)
    for c_idx, case in enumerate(cases):
        for idx in range(start, end):
            rng = random.Random(seed_base + c_idx * 50_000 + idx)
            ps, ys, ws, mw = _draw_ltt_case(rng, case)
            res = certify_ltt_3zone_thresholds(
                ps, ys, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05, weights=ws, max_weight=mw
            )
            if res is not None:
                hits[case] += 1
    return hits


def _run_suite3(pool: concurrent.futures.ProcessPoolExecutor | None, reps: int) -> dict[str, Any]:
    parts = _run_chunks(pool, _worker_suite3, reps, SEED_BASE + 300_000)
    delta = 0.05
    null_se = _prop_se(delta, reps)
    fwer_limit = delta + 3.0 * null_se
    out: dict[str, Any] = {}
    all_ok = True
    for case in ("rare_heavy_100", "hetero_boundary_20", "unweighted_boundary"):
        rate = sum(p[case] for p in parts) / reps
        ok = rate <= fwer_limit
        all_ok = all_ok and ok
        out[case] = {
            "passed": ok,
            "empirical_fwer": round(rate, 5),
            "nominal_delta": delta,
            "mc_se": round(_prop_se(rate, reps), 5),
            "upper_bound": round(fwer_limit, 5),
        }
    power = sum(p["clean_power"] for p in parts) / reps
    pow_ok = power >= 0.95
    all_ok = all_ok and pow_ok
    out["clean_power"] = {
        "passed": pow_ok,
        "empirical_power": round(power, 5),
        "mc_se": round(_prop_se(power, reps), 5),
    }
    return {"passed": all_ok, "replications": reps, "scenarios": out}


# ---------------------------------------------------------------------------
# Suite 4: Sequential E-C2ST Drift (Ville H0 across finite/fresh/telemetry + H1)
# ---------------------------------------------------------------------------


def _ec2st_finite_and_fresh(rng: random.Random) -> tuple[int, float, int, float]:
    from fused_engine.cluster.incremental_drift import SequentialEC2STMonitor

    ref = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(40)]
    mon_fin = SequentialEC2STMonitor(ref, alpha=0.05, seed=rng.randrange(1_000_000))
    for _ in range(6):
        mon_fin.update([[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(30)])

    ref2 = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(40)]
    mon_fr = SequentialEC2STMonitor(ref2, alpha=0.05, seed=rng.randrange(1_000_000))
    for _ in range(4):
        batch = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(10)]
        fresh = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(10)]
        mon_fr.update(batch, fresh_reference_vectors=fresh)
    return int(mon_fin.alarmed), mon_fin.wealth, int(mon_fr.alarmed), mon_fr.wealth


def _seed_drift_table(con: Any, table_name: str, pfx: str, rows: Sequence[tuple[float, float]]) -> None:
    import pyarrow as pa

    tbl = pa.table(
        {
            "unique_id_l": [f"{pfx}l{i}" for i in range(len(rows))],
            "unique_id_r": [f"{pfx}r{i}" for i in range(len(rows))],
            "match_weight": [r[0] for r in rows],
            "match_probability": [r[1] for r in rows],
        }
    )
    con.register("_tmp_mc_drift", tbl)
    if table_name == "scored_pairs":
        con.execute("CREATE OR REPLACE TABLE scored_pairs AS SELECT * FROM _tmp_mc_drift")
    else:
        con.execute("CREATE OR REPLACE TABLE _fused_inc_edges_overlay AS SELECT * FROM _tmp_mc_drift")


def _reset_mc_drift_state(con: Any, store: Any) -> None:
    from fused_engine import sqlutil as su
    from fused_engine.storage.models import ModelVersion

    su.drop_rel(con, "_fused_drift_ref_v0001")
    with store.uow() as sess:
        mv = sess.get(ModelVersion, "v0001")
        if mv is not None:
            mv.metrics_json = {}


def _ec2st_telemetry_h0_h1(con: Any, store: Any, rng: random.Random, idx: int) -> tuple[int, float, int]:
    from fused_engine.cluster.incremental_persist import telemetry as telem_mod
    from fused_engine.storage.models import ModelVersion

    def _draw_h0(n: int) -> list[tuple[float, float]]:
        return [(rng.gauss(0.0, 1.0), min(1.0, max(0.0, 0.5 + 0.1 * rng.gauss(0.0, 1.0)))) for _ in range(n)]

    # H0: 4 sorted batches of 10 via real _compute_drift_telemetry while mutating scored_pairs (40 -> 80 rows)
    _reset_mc_drift_state(con, store)
    _seed_drift_table(con, "scored_pairs", "b", _draw_h0(40))
    last_dt: dict[str, Any] = {"alarmed": False, "wealth": 1.0}
    for step_i in range(4):
        batch = sorted(_draw_h0(10), key=lambda r: r[0], reverse=True)
        _seed_drift_table(con, "_fused_inc_edges_overlay", f"s{step_i}_", batch)
        dt, _ = telem_mod._compute_drift_telemetry(con, store, "scored_pairs", "v0001", seed=idx)
        if dt is not None:
            last_dt = dt
            with store.uow() as sess:
                mv = sess.get(ModelVersion, "v0001")
                if mv is not None:
                    mv.metrics_json = {"drift_telemetry": dt}
        con.execute("INSERT INTO scored_pairs SELECT * FROM _fused_inc_edges_overlay")

    # H1: sorted shifted batch via real _compute_drift_telemetry
    _reset_mc_drift_state(con, store)
    _seed_drift_table(con, "scored_pairs", "h", _draw_h0(80))
    batch_h1 = sorted(
        [(rng.gauss(2.2, 1.0), min(1.0, max(0.0, 0.85 + 0.05 * rng.gauss(0.0, 1.0)))) for _ in range(80)],
        key=lambda r: r[0],
        reverse=True,
    )
    _seed_drift_table(con, "_fused_inc_edges_overlay", "h1_", batch_h1)
    dt_h1, _ = telem_mod._compute_drift_telemetry(con, store, "scored_pairs", "v0001", seed=idx + 99_991)
    h1_alarm = int(bool(dt_h1 and dt_h1.get("alarmed")))
    return int(bool(last_dt["alarmed"])), float(last_dt["wealth"]), h1_alarm


def _worker_suite4(args: tuple[int, int, int]) -> dict[str, Any]:
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    start, end, seed_base = args
    fin_fa = fr_fa = tel_fa = h1_hits = 0
    fin_w: list[float] = []
    fr_w: list[float] = []
    tel_w: list[float] = []
    with ProjectStore(":memory:") as store:
        store.initialize_layout("McSuite4")
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            for idx in range(start, end):
                rng = random.Random(seed_base + idx)
                a1, w1, a2, w2 = _ec2st_finite_and_fresh(rng)
                a3, w3, a4 = _ec2st_telemetry_h0_h1(con, store, rng, idx)
                fin_fa += a1
                fin_w.append(w1)
                fr_fa += a2
                fr_w.append(w2)
                tel_fa += a3
                tel_w.append(w3)
                h1_hits += a4
        finally:
            con.close()
    return {
        "fin_fa": fin_fa,
        "fin_w": fin_w,
        "fr_fa": fr_fa,
        "fr_w": fr_w,
        "tel_fa": tel_fa,
        "tel_w": tel_w,
        "h1_hits": h1_hits,
    }


def _run_suite4(pool: concurrent.futures.ProcessPoolExecutor | None, reps: int) -> dict[str, Any]:
    parts = _run_chunks(pool, _worker_suite4, reps, SEED_BASE + 400_000)
    alpha = 0.05
    fa_limit = alpha + 3.0 * _prop_se(alpha, reps)
    out: dict[str, Any] = {}
    all_ok = True
    for name, fa_key, w_key in (
        ("h0_finite_pool", "fin_fa", "fin_w"),
        ("h0_fresh_ref", "fr_fa", "fr_w"),
        ("h0_telemetry_multibatch", "tel_fa", "tel_w"),
    ):
        fa = sum(p[fa_key] for p in parts) / reps
        ws = [w for p in parts for w in p[w_key]]
        mean_w, se_w = _mean_se(ws)
        ok = fa <= fa_limit and mean_w <= 1.02
        all_ok = all_ok and ok
        out[name] = {
            "passed": ok,
            "false_alarm_rate": round(fa, 5),
            "fa_upper_bound": round(fa_limit, 5),
            "mean_wealth": round(mean_w, 5),
            "wealth_mc_se": round(se_w, 5),
        }
    power = sum(p["h1_hits"] for p in parts) / reps
    pow_ok = power >= 0.85
    all_ok = all_ok and pow_ok
    out["h1_telemetry_shift_power"] = {
        "passed": pow_ok,
        "empirical_power": round(power, 5),
        "mc_se": round(_prop_se(power, reps), 5),
    }
    return {"passed": all_ok, "replications": reps, "scenarios": out}


# ---------------------------------------------------------------------------
# Suite 5: Posterior MI & Barnard-Rubin (1999)
# ---------------------------------------------------------------------------


def _br99_draw(rng: random.Random, n: int, n_obs: int, m_imp: int) -> tuple[int, int]:
    from fused_engine.export.imputation import pool_rubin_rules

    n_mis = n - n_obs
    y_obs = [rng.gauss(0.0, 1.0) for _ in range(n_obs)]
    y_bar = math.fsum(y_obs) / n_obs
    ss_obs = math.fsum((y - y_bar) ** 2 for y in y_obs)
    qs: list[float] = []
    us: list[float] = []
    for _ in range(m_imp):
        chi2 = rng.gammavariate(0.5 * (n_obs - 1), 2.0)
        sigma2_star = ss_obs / max(chi2, 1e-12)
        mu_star = rng.gauss(y_bar, math.sqrt(sigma2_star / n_obs))
        y_imp = [rng.gauss(mu_star, math.sqrt(sigma2_star)) for _ in range(n_mis)]
        y_full = y_obs + y_imp
        q_m = math.fsum(y_full) / n
        u_m = math.fsum((y - q_m) ** 2 for y in y_full) / (n * (n - 1))
        qs.append(q_m)
        us.append(u_m)
    pooled = pool_rubin_rules(qs, us, df_com=float(n - 1))
    ci_lo = float(pooled["ci_95_low"] or 0.0)
    ci_hi = float(pooled["ci_95_high"] or 0.0)
    q_bar = float(pooled["q_bar"] or 0.0)
    se = float(pooled["se"] or 0.0)
    br_ok = 1 if (ci_lo <= 0.0 <= ci_hi) else 0
    norm_ok = 1 if (q_bar - 1.959963984540054 * se <= 0.0 <= q_bar + 1.959963984540054 * se) else 0
    return br_ok, norm_ok


def _worker_suite5(args: tuple[int, int, int]) -> dict[str, Any]:
    import duckdb

    from fused_engine.export import imputation as imp_mod

    start, end, seed_base = args
    br15 = norm15 = br30 = norm30 = 0
    edge_hits = [0, 0, 0]
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE mi_nodes (node VARCHAR); "
            "INSERT INTO mi_nodes VALUES ('u1'),('u2'),('u3'),('u4'),('u5'),('u6');"
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE);"
        )
        # Bidirectional + duplicate rows for 3 disjoint edges at p in {0.2, 0.5, 0.8}
        rows = [
            ("u1", "u2", 0.2),
            ("u2", "u1", 0.2),
            ("u1", "u2", 0.2),
            ("u3", "u4", 0.5),
            ("u4", "u3", 0.5),
            ("u3", "u4", 0.5),
            ("u5", "u6", 0.8),
            ("u6", "u5", 0.8),
            ("u5", "u6", 0.8),
        ]
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?)", rows)
        e_tbl = imp_mod._materialize_mi_edges_temp(con, None, None, False, "unique_id", None, "mi_nodes")
        for idx in range(start, end):
            rng = random.Random(seed_base + idx)
            b1, n1 = _br99_draw(rng, 15, 7, 3)
            b2, n2 = _br99_draw(rng, 30, 15, 5)
            br15 += b1
            norm15 += n1
            br30 += b2
            norm30 += n2

            imp_mod._run_mi_components_sql(con, e_tbl, seed_base + 50_000 + idx, "c_mc", "es_mc", "hk_mc")
            present = {str(r[0]) for r in con.execute("SELECT node FROM c_mc").fetchall()}
            if "u1" in present:
                edge_hits[0] += 1
            if "u3" in present:
                edge_hits[1] += 1
            if "u5" in present:
                edge_hits[2] += 1
    finally:
        con.close()
    return {"br15": br15, "norm15": norm15, "br30": br30, "norm30": norm30, "edge_hits": edge_hits}


def _run_suite5(pool: concurrent.futures.ProcessPoolExecutor | None, reps: int) -> dict[str, Any]:
    parts = _run_chunks(pool, _worker_suite5, reps, SEED_BASE + 500_000)
    c_br15 = sum(p["br15"] for p in parts) / reps
    c_n15 = sum(p["norm15"] for p in parts) / reps
    c_br30 = sum(p["br30"] for p in parts) / reps
    c_n30 = sum(p["norm30"] for p in parts) / reps
    ok_15 = abs(c_br15 - 0.95) <= 0.015 and c_br15 > c_n15
    ok_30 = abs(c_br30 - 0.95) <= 0.015 and c_br30 > c_n30

    edge_res: dict[str, Any] = {}
    ok_edges = True
    for i, p_true in enumerate((0.2, 0.5, 0.8)):
        emp_p = sum(p["edge_hits"][i] for p in parts) / reps
        se = _prop_se(p_true, reps)
        ok_p = abs(emp_p - p_true) <= 3.0 * se
        ok_edges = ok_edges and ok_p
        edge_res[f"p_{p_true:.1f}"] = {
            "passed": ok_p,
            "true_p": p_true,
            "emp_p": round(emp_p, 5),
            "bias": round(emp_p - p_true, 5),
            "mc_se": round(se, 5),
        }
    return {
        "passed": ok_15 and ok_30 and ok_edges,
        "replications": reps,
        "br99_n15_m3": {
            "passed": ok_15,
            "cov95_br99": round(c_br15, 5),
            "cov95_normal_196": round(c_n15, 5),
            "mc_se": round(_prop_se(c_br15, reps), 5),
        },
        "br99_n30_m5": {
            "passed": ok_30,
            "cov95_br99": round(c_br30, 5),
            "cov95_normal_196": round(c_n30, 5),
            "mc_se": round(_prop_se(c_br30, reps), 5),
        },
        "bidirectional_edge_inclusion": edge_res,
    }


# ---------------------------------------------------------------------------
# Suite 6: S2_br 128-Bit SimHash (Charikar angle, variance, bit balance & corr)
# ---------------------------------------------------------------------------


def _worker_suite6(args: tuple[int, int, int]) -> dict[str, Any]:
    from fused_engine.normalize.org_signature import simhash_128_from_features, simhash_128_hamming

    start, end, _ = args
    cos_grid = (0.0, 0.2, 0.5, 0.8, 0.95)
    inv_s2 = 1.0 / math.sqrt(2.0)
    agrs: dict[str, list[float]] = {f"cos_{c:.2f}": [] for c in cos_grid}
    sigs_zero: list[tuple[int, int]] = []
    for c_idx, cos_v in enumerate(cos_grid):
        key = f"cos_{cos_v:.2f}"
        sin_v = math.sqrt(max(0.0, 1.0 - cos_v * cos_v))
        for idx in range(start, end):
            u_vec = {f"s6_{c_idx}_{idx}_a": inv_s2, f"s6_{c_idx}_{idx}_b": inv_s2}
            v_vec = {
                f"s6_{c_idx}_{idx}_a": cos_v * inv_s2,
                f"s6_{c_idx}_{idx}_b": cos_v * inv_s2,
                f"s6_{c_idx}_{idx}_c": sin_v * inv_s2,
                f"s6_{c_idx}_{idx}_d": sin_v * inv_s2,
            }
            su = simhash_128_from_features(u_vec, seed=42)
            sv = simhash_128_from_features(v_vec, seed=42)
            agrs[key].append((128 - simhash_128_hamming(su, sv)) / 128.0)
            if c_idx == 0:
                sigs_zero.append(su)
    return {"agrs": agrs, "sigs_zero": sigs_zero}


def _transpose_bit_masks(sigs: Sequence[tuple[int, int]]) -> list[int]:
    col_masks = [0] * 128
    for r_idx, (lo, hi) in enumerate(sigs):
        bit = 1 << r_idx
        for offset, word in ((0, lo), (64, hi)):
            tmp = word
            while tmp:
                lsb = tmp & -tmp
                col_masks[offset + lsb.bit_length() - 1] |= bit
                tmp ^= lsb
    return col_masks


def _bit_balance_and_max_corr(sigs: Sequence[tuple[int, int]]) -> tuple[float, float, float]:
    n = len(sigs)
    col_masks = _transpose_bit_masks(sigs)
    ones = [m.bit_count() for m in col_masks]
    exp_ones = n / 2.0
    chi2 = math.fsum(((c - exp_ones) ** 2) / (n * 0.25) for c in ones)
    max_bal_dev = max(abs(c / n - 0.5) for c in ones)
    max_corr = 0.0
    for i in range(128):
        mi, ci = col_masks[i], ones[i]
        vi = ci * (n - ci)
        if vi <= 0:
            continue
        for j in range(i + 1, 128):
            cj = ones[j]
            vj = cj * (n - cj)
            if vj > 0:
                cij = (mi & col_masks[j]).bit_count()
                max_corr = max(max_corr, abs((n * cij - ci * cj) / math.sqrt(vi * vj)))
    return chi2, max_bal_dev, max_corr


def _run_suite6(pool: concurrent.futures.ProcessPoolExecutor | None, reps: int) -> dict[str, Any]:
    parts = _run_chunks(pool, _worker_suite6, reps, SEED_BASE + 600_000)
    cos_grid = (0.0, 0.2, 0.5, 0.8, 0.95)
    cos_res: dict[str, Any] = {}
    all_ok = True
    for cos_v in cos_grid:
        key = f"cos_{cos_v:.2f}"
        vals = [v for p in parts for v in p["agrs"][key]]
        p_theo = 1.0 - math.acos(cos_v) / math.pi
        theo_var = p_theo * (1.0 - p_theo) / 128.0
        mean_agr, _ = _mean_se(vals)
        emp_var = math.fsum((v - mean_agr) ** 2 for v in vals) / (reps - 1)
        theo_se = math.sqrt(theo_var / reps)
        var_ratio = emp_var / theo_var
        ok = abs(mean_agr - p_theo) <= 3.0 * theo_se and 0.90 <= var_ratio <= 1.10
        all_ok = all_ok and ok
        cos_res[key] = {
            "passed": ok,
            "theoretical_p": round(p_theo, 6),
            "empirical_mean": round(mean_agr, 6),
            "bias": round(mean_agr - p_theo, 6),
            "mc_se": round(theo_se, 6),
            "emp_var": round(emp_var, 7),
            "theo_var": round(theo_var, 7),
            "var_ratio": round(var_ratio, 4),
        }
    sigs_zero = [s for p in parts for s in p["sigs_zero"]]
    chi2, max_bal_dev, max_corr = _bit_balance_and_max_corr(sigs_zero)
    bits_ok = chi2 < 185.0 and max_bal_dev < 0.025 and max_corr < 0.05
    all_ok = all_ok and bits_ok
    return {
        "passed": all_ok,
        "replications": reps,
        "cosines": cos_res,
        "bit_diagnostics": {
            "passed": bits_ok,
            "balance_chi2_df128": round(chi2, 4),
            "max_bit_prob_dev": round(max_bal_dev, 5),
            "max_pairwise_abs_corr": round(max_corr, 5),
        },
    }


# ---------------------------------------------------------------------------
# Suite 7: Cleanlab Confident-Joint Noise Recovery & Dirichlet m-Shrinkage
# ---------------------------------------------------------------------------


def _multinomial_draw(rng: random.Random, n: int, probs: Sequence[float]) -> list[int]:
    counts = [0] * len(probs)
    c0, c1 = probs[0], probs[0] + probs[1]
    for _ in range(n):
        u = rng.random()
        if u <= c0:
            counts[0] += 1
        elif u <= c1:
            counts[1] += 1
        else:
            counts[2] += 1
    return counts


def _worker_suite7(args: tuple[int, int, int]) -> dict[str, Any]:
    from fused_engine.review.calibration import detect_noisy_labels_confident_learning
    from fused_engine.splink_layer.em import estimation as em_est

    start, end, seed_base = args
    m_true = (0.75, 0.20, 0.05)
    m_prior = [0.70, 0.22, 0.08]
    cv_vals = [2, 1, 0]
    comp: dict[str, Any] = {
        "output_column_name": "c_mc",
        "comparison_levels": [
            {"sql_condition": "NULL", "is_null_level": True},
            {"sql_condition": "l2", "m_probability": 0.7, "u_probability": 0.1},
            {"sql_condition": "l1", "m_probability": 0.2, "u_probability": 0.2},
            {"sql_condition": "l0", "m_probability": 0.1, "u_probability": 0.7},
        ],
    }

    recalls: list[float] = []
    fprs: list[float] = []
    mse_s: dict[int, list[float]] = {10: [], 25: [], 100: []}
    mse_m: dict[int, list[float]] = {10: [], 25: [], 100: []}

    for idx in range(start, end):
        rng = random.Random(seed_base + idx)
        n_half = 50
        feats = [[rng.gauss(-3.0, 0.7)] for _ in range(n_half)] + [[rng.gauss(3.0, 0.7)] for _ in range(n_half)]
        y_true = [0] * n_half + [1] * n_half
        flipped = [rng.random() < 0.15 for _ in range(2 * n_half)]
        y_obs = [1 - y if fl else y for y, fl in zip(y_true, flipped, strict=True)]
        keep_mask, _ = detect_noisy_labels_confident_learning(feats, y_obs, folds=5, l2=1.0, seed=idx)
        n_flip = sum(flipped)
        n_clean = len(flipped) - n_flip
        if n_flip > 0:
            recalls.append(sum(1 for k, fl in zip(keep_mask, flipped, strict=True) if (not k) and fl) / n_flip)
        if n_clean > 0:
            fprs.append(sum(1 for k, fl in zip(keep_mask, flipped, strict=True) if (not k) and (not fl)) / n_clean)

        for n_pos in (10, 25, 100):
            cnts = _multinomial_draw(rng, n_pos, m_true)
            lmap = {("c_mc", cv): float(c) for cv, c in zip(cv_vals, cnts, strict=True)}
            cmap = {"c_mc": float(n_pos)}
            out_s = em_est._shrink_comparison_m_dict(
                comp, cv_vals, m_prior, has_mu=True, level_counts=lmap, comp_counts=cmap, pos_cnt=n_pos, alpha_0=20.0
            )
            out_m = em_est._shrink_comparison_m_dict(
                comp, cv_vals, m_prior, has_mu=True, level_counts=lmap, comp_counts=cmap, pos_cnt=n_pos, alpha_0=0.0
            )
            ms_s = [float(lv["m_probability"]) for lv in out_s["comparison_levels"] if not lv.get("is_null_level")]
            ms_m = [float(lv["m_probability"]) for lv in out_m["comparison_levels"] if not lv.get("is_null_level")]
            mse_s[n_pos].append(sum((a - b) ** 2 for a, b in zip(ms_s, m_true, strict=True)))
            mse_m[n_pos].append(sum((a - b) ** 2 for a, b in zip(ms_m, m_true, strict=True)))

    return {"recalls": recalls, "fprs": fprs, "mse_s": mse_s, "mse_m": mse_m}


def _run_suite7(pool: concurrent.futures.ProcessPoolExecutor | None, reps: int) -> dict[str, Any]:
    parts = _run_chunks(pool, _worker_suite7, reps, SEED_BASE + 700_000)
    recalls = [v for p in parts for v in p["recalls"]]
    fprs = [v for p in parts for v in p["fprs"]]
    m_rec, se_rec = _mean_se(recalls)
    m_fpr, se_fpr = _mean_se(fprs)
    cl_ok = m_rec >= 0.80 and m_fpr <= 0.10

    dir_res: dict[str, Any] = {}
    dir_ok = True
    for n_pos in (10, 25, 100):
        ms_s = [v for p in parts for v in p["mse_s"][n_pos]]
        ms_m = [v for p in parts for v in p["mse_m"][n_pos]]
        mean_s, se_s = _mean_se(ms_s)
        mean_m, se_m = _mean_se(ms_m)
        ok_n = mean_s < mean_m
        dir_ok = dir_ok and ok_n
        dir_res[f"n_pos_{n_pos}"] = {
            "passed": ok_n,
            "mse_shrunk": round(mean_s, 6),
            "mse_shrunk_mc_se": round(se_s, 6),
            "mse_mle": round(mean_m, 6),
            "mse_mle_mc_se": round(se_m, 6),
            "mse_reduction_pct": round(100.0 * (1.0 - mean_s / max(mean_m, 1e-18)), 2),
        }
    return {
        "passed": cl_ok and dir_ok,
        "replications": reps,
        "cleanlab_symmetric_15pct": {
            "passed": cl_ok,
            "mean_recall": round(m_rec, 5),
            "recall_mc_se": round(se_rec, 5),
            "mean_false_flag_rate": round(m_fpr, 5),
            "false_flag_mc_se": round(se_fpr, 5),
        },
        "dirichlet_m_shrinkage": dir_res,
    }


def run_all_suites(reps: int, workers: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    suite_runners: list[tuple[str, Callable[[concurrent.futures.ProcessPoolExecutor | None, int], dict[str, Any]]]] = [
        ("1_stratified_ht_ci", _run_suite1),
        ("2_oasis_active_inference", _run_suite2),
        ("3_ltt_3zone_fwer", _run_suite3),
        ("4_sequential_ec2st_drift", _run_suite4),
        ("5_posterior_mi_barnard_rubin", _run_suite5),
        ("6_org_simhash_s2br", _run_suite6),
        ("7_cleanlab_dirichlet_shrinkage", _run_suite7),
    ]
    suites: dict[str, Any] = {}
    pool_cm = concurrent.futures.ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for name, runner in suite_runners:
            ts = time.perf_counter()
            res = runner(pool_cm, reps)
            res["elapsed_seconds"] = round(time.perf_counter() - ts, 3)
            suites[name] = res
            status = "PASS" if res["passed"] else "FAIL"
            print(f"[{status}] {name} (R={reps}, {res['elapsed_seconds']}s)", flush=True)
    finally:
        if pool_cm is not None:
            pool_cm.shutdown(wait=True)

    all_passed = all(bool(s["passed"]) for s in suites.values())
    return {
        "schema_version": 1,
        "git_commit": _git_commit_for_sources(),
        "source_sha256": _collect_source_hashes(),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed_base": SEED_BASE,
        "replications": reps,
        "workers": workers,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "all_passed": all_passed,
        "suites": suites,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run R=10,000 Monte Carlo verification for FUSE math modules.")
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS, help="Replications per scenario (default: 10000)")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 4, 12),
        help="ProcessPoolExecutor worker count (default: min(cpu_count, 12))",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON artifact path")
    args = parser.parse_args(argv)
    if args.reps < 10 or args.workers < 1:
        print("reps must be >= 10 and workers must be >= 1", file=sys.stderr)
        return 2

    report = run_all_suites(args.reps, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} (all_passed={report['all_passed']}, elapsed={report['elapsed_seconds']}s)")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
