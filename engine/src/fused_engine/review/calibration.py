"""Cleanlab noisy-label detection, noise-aware Beta calibration, and LTT 3-zone thresholds."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from fused_engine.sqlutil import clamp_prob as _clip_prob
from fused_engine.sqlutil import finite_float as _finite_float
from fused_engine.sqlutil import non_bool_int as _non_bool_int
from fused_engine.sqlutil import sigmoid as _sigmoid

if TYPE_CHECKING:
    from collections.abc import Sequence


def _solve_linear_system(mat: list[list[float]], rhs: list[float]) -> list[float]:
    m = len(rhs)
    aug = [[*row, rhs[i]] for i, row in enumerate(mat)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            continue
        aug[col], aug[piv] = aug[piv], aug[col]
        denom = aug[col][col]
        for r in range(col + 1, m):
            factor = aug[r][col] / denom
            for c in range(col, m + 1):
                aug[r][c] -= factor * aug[col][c]
    sol = [0.0] * m
    for r in range(m - 1, -1, -1):
        denom = aug[r][r]
        if abs(denom) < 1e-12:
            continue
        sol[r] = (aug[r][m] - sum(aug[r][c] * sol[c] for c in range(r + 1, m))) / denom
    return sol


def _standardize_fold(tr_x: Sequence[Sequence[float]]) -> tuple[list[list[float]], list[tuple[float, float, float]]]:
    d = len(tr_x[0]) if tr_x else 0
    m = len(tr_x)
    stats: list[tuple[float, float, float]] = []
    for j in range(d):
        max_abs = max((abs(row[j]) for row in tr_x), default=0.0)
        if max_abs == 0.0:
            stats.append((0.0, 0.0, 0.0))
            continue
        us = [row[j] / max_abs for row in tr_x]
        mu_u = sum(us) / m
        sd_u = math.sqrt(sum((u - mu_u) ** 2 for u in us) / m)
        stats.append((max_abs, mu_u, sd_u))
    return [_apply_standardize_row(row, stats) for row in tr_x], stats


def _apply_standardize_row(row: Sequence[float], stats: Sequence[tuple[float, float, float]]) -> list[float]:
    out: list[float] = []
    for x, (max_abs, mu_u, sd_u) in zip(row, stats, strict=True):
        if max_abs == 0.0 or sd_u <= 1e-12:
            out.append(0.0)
            continue
        u = x / max_abs
        if not math.isfinite(u):
            out.append(math.copysign(1e6, x))
        else:
            z = (u - mu_u) / sd_u
            out.append(max(-1e6, min(1e6, z)) if math.isfinite(z) else math.copysign(1e6, u - mu_u))
    return out


def _logistic_nll(
    xs: Sequence[Sequence[float]], ys: Sequence[int], theta: Sequence[float], reg: Sequence[float]
) -> float:
    nll = 0.5 * sum(r * t * t for r, t in zip(reg, theta, strict=True))
    for row, y in zip(xs, ys, strict=True):
        z = theta[0] + sum(t * x for t, x in zip(theta[1:], row, strict=True))
        if not math.isfinite(z):
            return math.inf
        log1p_exp = (z + math.log1p(math.exp(-z))) if z >= 0.0 else math.log1p(math.exp(z))
        nll += log1p_exp - y * z
    return nll


def _logistic_grad_hess(
    xs: Sequence[Sequence[float]], ys: Sequence[int], theta: Sequence[float], reg: Sequence[float]
) -> tuple[list[float], list[list[float]]]:
    m = len(theta)
    grad = [reg[j] * theta[j] for j in range(m)]
    hess = [[max(reg[i], 1e-8) if i == j else 0.0 for j in range(m)] for i in range(m)]
    for row, y in zip(xs, ys, strict=True):
        x_ext = [1.0, *row]
        p = _sigmoid(sum(t * x for t, x in zip(theta, x_ext, strict=True)))
        diff = p - float(y)
        wt = max(1e-9, p * (1.0 - p))
        for a in range(m):
            grad[a] += diff * x_ext[a]
            for b in range(a, m):
                hess[a][b] += wt * x_ext[a] * x_ext[b]
    for a in range(m):
        for b in range(a):
            hess[a][b] = hess[b][a]
    return grad, hess


def _logistic_backtrack(
    xs: Sequence[Sequence[float]],
    ys: Sequence[int],
    theta: Sequence[float],
    step: Sequence[float],
    reg: Sequence[float],
    cur_nll: float,
    dir_deriv: float,
) -> tuple[list[float], float, bool, float]:
    max_s = max((abs(s) for s in step), default=0.0)
    alpha = min(1.0, 5.0 / max_s) if max_s > 5.0 else 1.0
    for _ in range(20):
        cand = [t - alpha * s for t, s in zip(theta, step, strict=True)]
        cand_nll = _logistic_nll(xs, ys, cand, reg)
        if math.isfinite(cand_nll) and cand_nll <= cur_nll - 1e-4 * alpha * dir_deriv:
            return cand, cand_nll, True, alpha * max_s
        alpha *= 0.5
    return list(theta), cur_nll, False, 0.0


def _fit_l2_logistic(xs: Sequence[Sequence[float]], ys: Sequence[int], l2: float) -> list[float]:
    d = len(xs[0]) if xs else 0
    theta = [0.0] * (d + 1)
    reg = [1e-6, *([l2] * d)]
    cur_nll = _logistic_nll(xs, ys, theta, reg)
    for _ in range(25):
        grad, hess = _logistic_grad_hess(xs, ys, theta, reg)
        step = _solve_linear_system(hess, grad)
        dir_deriv = sum(g * s for g, s in zip(grad, step, strict=True))
        if not math.isfinite(dir_deriv) or dir_deriv <= 1e-12:
            break
        theta, cur_nll, accepted, step_sz = _logistic_backtrack(xs, ys, theta, step, reg, cur_nll, dir_deriv)
        if not accepted or step_sz < 1e-6:
            break
    return theta


def _stratified_fold_ids(labels: Sequence[int], k: int, *, seed: int = 42) -> list[int]:
    rng = random.Random(seed)
    pos = [i for i, y in enumerate(labels) if y == 1]
    neg = [i for i, y in enumerate(labels) if y == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    fold_ids = [0] * len(labels)
    for rank, idx in enumerate(pos):
        fold_ids[idx] = rank % k
    for rank, idx in enumerate(neg):
        fold_ids[idx] = rank % k
    return fold_ids


def _binary_label(raw_y: float | int) -> int:
    val = _finite_float(raw_y, "labels")
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"labels must lie in [0.0, 1.0], got {raw_y!r}")
    return 1 if val >= 0.5 else 0


def _clean_cl_inputs(
    features: Sequence[Sequence[float]], labels: Sequence[float | int]
) -> tuple[list[list[float]], list[int]]:
    d = len(features[0])
    clean_x: list[list[float]] = []
    for row in features:
        if len(row) != d:
            raise ValueError("Invalid inconsistent feature dimensions")
        clean_x.append([_finite_float(x, "features") for x in row])
    bin_y = [_binary_label(y) for y in labels]
    return clean_x, bin_y


def _confident_joint_counts(oof_p: Sequence[float], bin_y: Sequence[int], t_0: float, t_1: float) -> list[list[int]]:
    counts = [[0, 0], [0, 0]]
    eps = 1e-12
    for p, y in zip(oof_p, bin_y, strict=True):
        p0, p1 = 1.0 - p, p
        m0, m1 = p0 >= t_0 - eps, p1 >= t_1 - eps
        if m0 and m1:
            counts[y][1 if p1 >= p0 else 0] += 1
        elif m1:
            counts[y][1] += 1
        elif m0:
            counts[y][0] += 1
    return counts


def compute_calibrated_confident_joint(
    oof_p: Sequence[float], bin_y: Sequence[int]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute Northcutt et al. (2021) Eqs. 1-3 calibrated confident joint Q_{y_tilde, y*}."""
    n = len(bin_y)
    if n == 0 or len(oof_p) != n:
        return ((0.0, 0.0), (0.0, 0.0))
    pos_scores = [oof_p[i] for i in range(n) if bin_y[i] == 1]
    neg_scores = [1.0 - oof_p[i] for i in range(n) if bin_y[i] == 0]
    if not pos_scores or not neg_scores:
        return ((0.0, 0.0), (0.0, 0.0))
    counts = _confident_joint_counts(oof_p, bin_y, sum(neg_scores) / len(neg_scores), sum(pos_scores) / len(pos_scores))
    n_by_cls = (len(neg_scores), len(pos_scores))
    cal = [[0.0, 0.0], [0.0, 0.0]]
    for cls in (0, 1):
        row_s = counts[cls][0] + counts[cls][1]
        if row_s > 0:
            scale = n_by_cls[cls] / row_s
            cal[cls][0], cal[cls][1] = counts[cls][0] * scale, counts[cls][1] * scale
    tot = cal[0][0] + cal[0][1] + cal[1][0] + cal[1][1]
    if tot <= 0.0:
        return ((0.0, 0.0), (0.0, 0.0))
    return ((cal[0][0] / tot, cal[0][1] / tot), (cal[1][0] / tot, cal[1][1] / tot))


def _pbnr_keep_mask(oof_p: Sequence[float], bin_y: Sequence[int]) -> list[bool]:
    n = len(bin_y)
    q_joint = compute_calibrated_confident_joint(oof_p, bin_y)
    keep = [True] * n
    k_01 = min(sum(1 for y in bin_y if y == 0), round(n * q_joint[0][1]))
    k_10 = min(sum(1 for y in bin_y if y == 1), round(n * q_joint[1][0]))
    if k_01 > 0:
        neg_ranked = sorted((i for i in range(n) if bin_y[i] == 0), key=lambda i: (-oof_p[i], i))
        for idx in neg_ranked[:k_01]:
            keep[idx] = False
    if k_10 > 0:
        pos_ranked = sorted((i for i in range(n) if bin_y[i] == 1), key=lambda i: (oof_p[i], i))
        for idx in pos_ranked[:k_10]:
            keep[idx] = False
    return keep


def detect_noisy_labels_confident_learning(
    features: Sequence[Sequence[float]],
    labels: Sequence[float | int],
    *,
    folds: int = 5,
    l2: float = 2.0,
    seed: int = 42,
) -> tuple[list[bool], list[float]]:
    folds_i = _non_bool_int(folds, "folds")
    l2_f = _finite_float(l2, "l2")
    seed_i = _non_bool_int(seed, "seed")
    if len(features) != len(labels) or folds_i < 2 or l2_f < 0.0:
        raise ValueError("Invalid features/labels length, folds < 2, or negative l2")
    n = len(labels)
    if n == 0:
        return [], []
    clean_x, bin_y = _clean_cl_inputs(features, labels)
    n_pos = sum(bin_y)
    if n_pos < 2 or (n - n_pos) < 2:
        return [True] * n, [1.0] * n
    k = min(folds_i, n)
    fold_ids = _stratified_fold_ids(bin_y, k, seed=seed_i)
    oof_p = [0.5] * n
    for f in range(k):
        tr_x_raw = [clean_x[i] for i in range(n) if fold_ids[i] != f]
        tr_y = [bin_y[i] for i in range(n) if fold_ids[i] != f]
        tr_x, stats = _standardize_fold(tr_x_raw)
        theta = _fit_l2_logistic(tr_x, tr_y, l2_f)
        for i in range(n):
            if fold_ids[i] == f:
                z_row = _apply_standardize_row(clean_x[i], stats)
                oof_p[i] = _sigmoid(theta[0] + sum(t * x for t, x in zip(theta[1:], z_row, strict=True)))
    self_conf = [oof_p[i] if bin_y[i] == 1 else 1.0 - oof_p[i] for i in range(n)]
    return _pbnr_keep_mask(oof_p, bin_y), self_conf


def apply_beta_calibration(raw_probs: Sequence[float], a: float, b: float, c: float) -> list[float]:
    a_f = _finite_float(a, "a")
    b_f = _finite_float(b, "b")
    c_f = _finite_float(c, "c")
    return [_sigmoid(a_f * math.log(cp := _clip_prob(p)) - b_f * math.log(1.0 - cp) + c_f) for p in raw_probs]


def _eta_penalty(eta: float, max_eta: float) -> float:
    if eta < 0.0:
        return 1e4 * eta * eta
    if eta > max_eta:
        return 1e4 * (eta - max_eta) ** 2
    return 0.0


def _beta_nll(
    params: Sequence[float],
    lp: Sequence[float],
    l1p: Sequence[float],
    ys: Sequence[float],
    max_eta: float,
    weights: Sequence[float] | None = None,
) -> float:
    is_asym = len(params) == 5
    a, b, c = params[0], params[1], params[2]
    eta_01 = params[3]
    eta_10 = params[4] if is_asym else params[3]
    pen = (1e4 * a * a if a < 0.0 else 0.0) + (1e4 * b * b if b < 0.0 else 0.0) + _eta_penalty(eta_01, max_eta)
    if is_asym:
        pen += _eta_penalty(eta_10, max_eta)
    a_c, b_c = max(0.0, a), max(0.0, b)
    e01_c = min(max_eta, max(0.0, eta_01))
    e10_c = min(max_eta, max(0.0, eta_10))
    slope = 1.0 - e01_c - e10_c
    nll = 0.0
    w_sum = 0.0
    w_sq = 0.0
    for idx, (lpi, l1pi, y) in enumerate(zip(lp, l1p, ys, strict=True)):
        w = 1.0 if weights is None else weights[idx]
        z = a_c * lpi - b_c * l1pi + c
        q = (1.0 / (1.0 + math.exp(-min(z, 500.0)))) if z >= 0.0 else ((ez := math.exp(max(z, -500.0))) / (1.0 + ez))
        q_obs = e01_c + slope * q
        q_obs = 1e-12 if q_obs < 1e-12 else (1.0 - 1e-12 if q_obs > 1.0 - 1e-12 else q_obs)
        nll -= w * (y * math.log(q_obs) + (1.0 - y) * math.log(1.0 - q_obs))
        w_sum += w
        w_sq += w * w
    n_eff = ((w_sum * w_sum) / w_sq) if (weights is not None and w_sq > 0.0) else float(max(1, len(ys)))
    eta_reg = (e01_c * e01_c + e10_c * e10_c) if is_asym else (e01_c * e01_c)
    reg = (0.05 / max(1.0, n_eff)) * ((a_c - 1.0) ** 2 + (b_c - 1.0) ** 2 + c * c + eta_reg)
    return nll / max(1e-12, w_sum) + reg + pen


def _nm_contract_or_shrink(
    simplex: list[tuple[float, list[float]]],
    centroid: Sequence[float],
    refl: Sequence[float],
    f_refl: float,
    lp: Sequence[float],
    l1p: Sequence[float],
    ys: Sequence[float],
    max_eta: float,
    weights: Sequence[float] | None = None,
) -> list[tuple[float, list[float]]]:
    dim = len(simplex) - 1
    worst_val, worst_pt = simplex[-1]
    if f_refl < worst_val:
        out_c = [centroid[j] + 0.5 * (refl[j] - centroid[j]) for j in range(dim)]
        f_out = _beta_nll(out_c, lp, l1p, ys, max_eta, weights)
        if f_out <= f_refl:
            simplex[-1] = (f_out, out_c)
            return simplex
    else:
        in_c = [centroid[j] + 0.5 * (worst_pt[j] - centroid[j]) for j in range(dim)]
        f_in = _beta_nll(in_c, lp, l1p, ys, max_eta, weights)
        if f_in < worst_val:
            simplex[-1] = (f_in, in_c)
            return simplex
    best_pt = simplex[0][1]
    return [simplex[0]] + [
        (
            _beta_nll(
                pt := [best_pt[j] + 0.5 * (simplex[i][1][j] - best_pt[j]) for j in range(dim)],
                lp,
                l1p,
                ys,
                max_eta,
                weights,
            ),
            pt,
        )
        for i in range(1, dim + 1)
    ]


def _nm_simplex_step(
    simplex: list[tuple[float, list[float]]],
    lp: Sequence[float],
    l1p: Sequence[float],
    ys: Sequence[float],
    max_eta: float,
    weights: Sequence[float] | None = None,
) -> list[tuple[float, list[float]]]:
    dim = len(simplex) - 1
    centroid = [sum(simplex[i][1][j] for i in range(dim)) / dim for j in range(dim)]
    worst_pt = simplex[-1][1]
    refl = [centroid[j] + (centroid[j] - worst_pt[j]) for j in range(dim)]
    f_refl = _beta_nll(refl, lp, l1p, ys, max_eta, weights)
    if simplex[0][0] <= f_refl < simplex[-2][0]:
        simplex[-1] = (f_refl, refl)
        return simplex
    if f_refl < simplex[0][0]:
        exp_pt = [centroid[j] + 2.0 * (refl[j] - centroid[j]) for j in range(dim)]
        f_exp = _beta_nll(exp_pt, lp, l1p, ys, max_eta, weights)
        simplex[-1] = (f_exp, exp_pt) if f_exp < f_refl else (f_refl, refl)
        return simplex
    return _nm_contract_or_shrink(simplex, centroid, refl, f_refl, lp, l1p, ys, max_eta, weights)


def _run_beta_nelder_mead(
    start: Sequence[float],
    lp: Sequence[float],
    l1p: Sequence[float],
    ys: Sequence[float],
    max_eta: float,
    weights: Sequence[float] | None = None,
) -> tuple[float, list[float]]:
    dim = len(start)
    eta_step = max(0.05, 0.3 * max_eta)
    steps = (0.5, 0.5, 0.5, eta_step, eta_step)[:dim]
    pts = [list(start)] + [[start[j] + (steps[j] if j == i else 0.0) for j in range(dim)] for i in range(dim)]
    simplex = [(_beta_nll(pt, lp, l1p, ys, max_eta, weights), pt) for pt in pts]
    for _ in range(380):
        simplex.sort(key=lambda item: item[0])
        if simplex[-1][0] - simplex[0][0] < 1e-8:
            break
        simplex = _nm_simplex_step(simplex, lp, l1p, ys, max_eta, weights)
    simplex.sort(key=lambda item: item[0])
    return simplex[0]


def _validate_beta_weights(weights: Sequence[float] | None, n: int) -> list[float] | None:
    if weights is None:
        return None
    if len(weights) != n:
        raise ValueError("weights and raw_probs must have equal length")
    ws = [_finite_float(w, "weights") for w in weights]
    if any(w <= 0.0 for w in ws):
        raise ValueError("weights must be strictly positive")
    return ws


def fit_asymmetric_beta_calibration(
    raw_probs: Sequence[float],
    labels: Sequence[float | int],
    *,
    max_eta: float = 0.30,
    weights: Sequence[float] | None = None,
) -> tuple[float, float, float, float, float]:
    """Fit class-conditional asymmetric noise-aware Beta calibration (a, b, c, eta_01, eta_10)."""
    eta_f = _finite_float(max_eta, "max_eta")
    if len(raw_probs) != len(labels) or not (0.0 <= eta_f < 0.5):
        raise ValueError("raw_probs and labels must match in length and max_eta must lie in [0, 0.5)")
    ws = _validate_beta_weights(weights, len(raw_probs))
    if not raw_probs:
        return 1.0, 1.0, 0.0, 0.0, 0.0
    clipped = [_clip_prob(p) for p in raw_probs]
    lp = [math.log(p) for p in clipped]
    l1p = [math.log(1.0 - p) for p in clipped]
    ys = [float(_binary_label(y)) for y in labels]
    m_eta = min(0.10, eta_f)
    starts: list[tuple[float, ...]] = [(1.0, 1.0, 0.0, 0.0, 0.0)]
    if eta_f > 0.0:
        starts.extend(((1.0, 1.0, 0.0, m_eta, m_eta), (1.0, 1.0, 0.0, 0.0, m_eta)))
    best_val, best = min((_run_beta_nelder_mead(st, lp, l1p, ys, eta_f, ws) for st in starts), key=lambda item: item[0])
    _ = best_val
    return (max(0.0, best[0]), max(0.0, best[1]), best[2], min(eta_f, max(0.0, best[3])), min(eta_f, max(0.0, best[4])))


def fit_noise_aware_beta_calibration(
    raw_probs: Sequence[float],
    labels: Sequence[float | int],
    *,
    max_eta: float = 0.30,
    weights: Sequence[float] | None = None,
) -> tuple[float, float, float, float]:
    a, b, c, e01, e10 = fit_asymmetric_beta_calibration(raw_probs, labels, max_eta=max_eta, weights=weights)
    return a, b, c, 0.5 * (e01 + e10)


def _binom_cdf_le(k: int, n: int, alpha: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    if k < 0:
        return 0.0
    if not (0.0 < alpha < 1.0):
        return 1.0
    la, l1a = math.log(alpha), math.log1p(-alpha)
    ln_fact_n = math.lgamma(n + 1)
    log_terms = [ln_fact_n - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * la + (n - j) * l1a for j in range(k + 1)]
    m_log = max(log_terms)
    return min(1.0, math.exp(m_log) * sum(math.exp(t - m_log) for t in log_terms))


_BET_FRACS: tuple[float, ...] = (1.0, 0.90, 0.75, 0.55, 0.35, 0.20, 0.10, 0.04)
_BET_PRIORS: tuple[float, ...] = (0.40, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04)


def _betting_component_log_wealth(
    ws: Sequence[float], errs: Sequence[int] | None, max_weight: float, alpha: float, lam: float
) -> float | None:
    lfactors: list[float] = []
    if errs is None:
        for w in ws:
            lfactors.append(math.log1p(lam * (w / max_weight) * alpha))
        return math.fsum(lfactors)
    for w, err in zip(ws, errs, strict=True):
        factor = 1.0 + lam * (w / max_weight) * (alpha - err)
        if factor <= 0.0:
            return None
        lfactors.append(math.log(factor))
    return math.fsum(lfactors)


def _weighted_betting_p_value(
    ws: Sequence[float], errs: Sequence[int] | None, max_weight: float, alpha: float
) -> float:
    """Finite-sample valid Waudby-Smith & Ramdas (2024) fixed-prior betting-mixture e-value p-value."""
    if not ws or max_weight <= 0.0 or not (0.0 < alpha < 1.0) or (1.0 - alpha) <= 0.0:
        return 1.0
    log_terms: list[float] = []
    for frac, prior in zip(_BET_FRACS, _BET_PRIORS, strict=True):
        lam = frac / (1.0 - alpha)
        lw = _betting_component_log_wealth(ws, errs, max_weight, alpha, lam)
        if lw is not None:
            log_terms.append(math.log(prior) + lw)
    if not log_terms:
        return 1.0
    m_log = max(log_terms)
    log_e = m_log + math.log(sum(math.exp(t - m_log) for t in log_terms))
    return 1.0 if log_e <= 0.0 else min(1.0, math.exp(-log_e))


def _resolve_ltt_grid(
    custom_grid: Sequence[float] | None, grid_steps: int, *, name: str = "upper_grid"
) -> tuple[float, ...]:
    steps = _non_bool_int(grid_steps, "grid_steps")
    if steps < 2:
        raise ValueError("grid_steps must be >= 2")
    if custom_grid is None:
        return tuple(step / steps for step in range(steps - 1, 0, -1))
    if not custom_grid:
        raise ValueError(f"{name} must be non-empty")
    vals = sorted({_finite_float(g, name) for g in custom_grid}, reverse=True)
    if any(not (0.0 < g < 1.0) for g in vals):
        raise ValueError(f"{name} thresholds must lie strictly in (0.0, 1.0)")
    return tuple(vals)


def _resolve_ltt_lower_grid(
    upper_grid: Sequence[float] | None, lower_grid: Sequence[float] | None, up_grid: Sequence[float], grid_steps: int
) -> tuple[float, ...]:
    if lower_grid is not None:
        return tuple(reversed(_resolve_ltt_grid(lower_grid, grid_steps, name="lower_grid")))
    if upper_grid is not None:
        return tuple(sorted({round(1.0 - g, 12) for g in up_grid}))
    return tuple(step / grid_steps for step in range(1, grid_steps))


def _validate_ltt_max_weight(max_weight: float | None, w_max: float | None, *, is_uniform: bool) -> float:
    mw_val: float | None = None
    if max_weight is not None:
        mw_val = _finite_float(max_weight, "max_weight")
        if mw_val <= 0.0:
            raise ValueError("max_weight must be strictly positive")
    if w_max is None:
        return mw_val if mw_val is not None else 1.0
    if not is_uniform and mw_val is None:
        raise ValueError("max_weight is required for non-uniform weights")
    if mw_val is not None and mw_val < w_max:
        raise ValueError("max_weight must be >= max(weights)")
    return mw_val if mw_val is not None else w_max


def _resolve_ltt_weights(
    weights: Sequence[float] | None,
    sample_weights: Sequence[float] | None,
    n_probs: int,
    max_weight: float | None = None,
) -> tuple[list[float] | None, bool, float]:
    if weights is not None and sample_weights is not None:
        raise ValueError("Specify only one of weights or sample_weights")
    raw = weights if weights is not None else sample_weights
    if raw is None:
        eff_mw = _validate_ltt_max_weight(max_weight, 1.0 if n_probs > 0 else None, is_uniform=True)
        is_unif = max_weight is None or n_probs == 0 or math.isclose(eff_mw, 1.0, rel_tol=1e-9, abs_tol=0.0)
        return None, is_unif, eff_mw
    if len(raw) != n_probs:
        raise ValueError("weights and cal_probs must have equal length")
    if not raw:
        return [], True, _validate_ltt_max_weight(max_weight, None, is_uniform=True)
    ws = [_finite_float(w, "weights") for w in raw]
    if any(w <= 0.0 for w in ws):
        raise ValueError("weights must be strictly positive")
    w_min, w_max = min(ws), max(ws)
    sample_uniform = math.isclose(w_min, w_max, rel_tol=1e-9, abs_tol=0.0)
    eff_mw = _validate_ltt_max_weight(max_weight, w_max, is_uniform=sample_uniform)
    is_uniform = sample_uniform and math.isclose(eff_mw, w_min, rel_tol=1e-9, abs_tol=0.0)
    return ws, is_uniform, eff_mw


def _region_items(
    pairs: Sequence[tuple[float, int, float]], tau: float, *, is_upper: bool
) -> tuple[list[float], list[int]]:
    ws: list[float] = []
    errs: list[int] = []
    for p, y, w in pairs:
        if (p >= tau) if is_upper else (p <= tau):
            ws.append(w)
            errs.append((1 - y) if is_upper else y)
    return ws, errs


def _fst_certify_tail(
    pairs: Sequence[tuple[float, int, float]],
    grid: Sequence[float],
    *,
    alpha: float,
    delta_half: float,
    uniform: bool,
    max_weight: float,
    is_upper: bool,
) -> list[float]:
    """Holm-Bonferroni finite-sample FWER-controlled LTT certification over all grid thresholds."""
    if not grid or delta_half <= 0.0:
        return []
    k_grid = len(grid)
    p_vals: list[float] = []
    first_for_m: list[bool] = []
    prev_m = -1
    prev_p = 1.0
    for tau in grid:
        ws, errs = _region_items(pairs, tau, is_upper=is_upper)
        m = len(ws)
        if m == 0:
            p_val = 1.0
            first_for_m.append(False)
        elif m == prev_m:
            p_val = prev_p
            first_for_m.append(False)
        else:
            p_val = (
                _binom_cdf_le(sum(errs), m, alpha)
                if uniform
                else _weighted_betting_p_value(ws, errs, max_weight, alpha)
            )
            prev_m, prev_p = m, p_val
            first_for_m.append(True)
        p_vals.append(p_val)
    rejected = [False] * k_grid
    for rank, (p_val, idx) in enumerate(sorted((pv, i) for i, pv in enumerate(p_vals))):
        if p_val <= delta_half / (k_grid - rank):
            rejected[idx] = True
        else:
            break
    return [tau for idx, tau in enumerate(grid) if rejected[idx] and first_for_m[idx]]


def _select_non_crossing_pair(lo_prefix: Sequence[float], hi_prefix: Sequence[float]) -> tuple[float, float] | None:
    valid = [(lo, hi) for lo in lo_prefix for hi in hi_prefix if lo <= hi]
    return min(valid, key=lambda pair: pair[1] - pair[0]) if valid else None


def _validate_ltt_args(
    n_probs: int, n_labels: int, alpha_fdr: float, alpha_fnr: float, delta: float
) -> tuple[float, float, float]:
    a_fdr = _finite_float(alpha_fdr, "alpha_fdr")
    a_fnr = _finite_float(alpha_fnr, "alpha_fnr")
    d_val = _finite_float(delta, "delta")
    if n_probs != n_labels:
        raise ValueError("cal_probs and labels must have equal length")
    if not (0.0 < a_fdr < 1.0) or not (0.0 < a_fnr < 1.0) or not (0.0 < d_val < 1.0):
        raise ValueError("alpha_fdr, alpha_fnr, and delta must lie in (0, 1)")
    return a_fdr, a_fnr, d_val


def certify_ltt_3zone_thresholds(
    cal_probs: Sequence[float],
    labels: Sequence[float | int],
    *,
    alpha_fdr: float = 0.05,
    alpha_fnr: float = 0.05,
    delta: float = 0.05,
    grid_steps: int = 100,
    upper_grid: Sequence[float] | None = None,
    lower_grid: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
    sample_weights: Sequence[float] | None = None,
    max_weight: float | None = None,
) -> tuple[float, float] | None:
    """Certify 3-zone (tau_lo, tau_hi) thresholds over full (0, 1) with optional importance weights."""
    a_fdr, a_fnr, d_val = _validate_ltt_args(len(cal_probs), len(labels), alpha_fdr, alpha_fnr, delta)
    up_grid = _resolve_ltt_grid(upper_grid, grid_steps, name="upper_grid")
    lo_grid = _resolve_ltt_lower_grid(upper_grid, lower_grid, up_grid, grid_steps)
    ws, is_uniform, eff_max_weight = _resolve_ltt_weights(weights, sample_weights, len(cal_probs), max_weight)
    pairs = [
        (min(1.0, max(0.0, _finite_float(p, "cal_probs"))), _binary_label(y), 1.0 if ws is None else ws[i])
        for i, (p, y) in enumerate(zip(cal_probs, labels, strict=True))
    ]
    if not pairs:
        return None
    hi_prefix = _fst_certify_tail(
        pairs,
        up_grid,
        alpha=a_fdr,
        delta_half=d_val / 2.0,
        uniform=is_uniform,
        max_weight=eff_max_weight,
        is_upper=True,
    )
    if not hi_prefix:
        return None
    lo_prefix = _fst_certify_tail(
        pairs,
        lo_grid,
        alpha=a_fnr,
        delta_half=d_val / 2.0,
        uniform=is_uniform,
        max_weight=eff_max_weight,
        is_upper=False,
    )
    if not lo_prefix:
        return None
    return _select_non_crossing_pair(lo_prefix, hi_prefix)
