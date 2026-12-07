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


def _logistic_grad_hess(
    xs: Sequence[Sequence[float]], ys: Sequence[int], theta: Sequence[float], reg: Sequence[float]
) -> tuple[list[float], list[list[float]]]:
    m = len(theta)
    grad = [reg[j] * theta[j] for j in range(m)]
    hess = [[reg[i] if i == j else 0.0 for j in range(m)] for i in range(m)]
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


def _fit_l2_logistic(xs: Sequence[Sequence[float]], ys: Sequence[int], l2: float) -> list[float]:
    d = len(xs[0]) if xs else 0
    theta = [0.0] * (d + 1)
    reg = [1e-6, *([l2] * d)]
    for _ in range(25):
        grad, hess = _logistic_grad_hess(xs, ys, theta, reg)
        step = _solve_linear_system(hess, grad)
        max_s = max((abs(s) for s in step), default=0.0)
        scale = min(1.0, 5.0 / max_s) if max_s > 5.0 else 1.0
        theta = [t - scale * s for t, s in zip(theta, step, strict=True)]
        if max_s < 1e-6:
            break
    return theta


def _stratified_fold_ids(labels: Sequence[int], k: int) -> list[int]:
    rng = random.Random(42)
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


def _clean_cl_inputs(features: Sequence[Sequence[float]], labels: Sequence[int]) -> tuple[list[list[float]], list[int]]:
    d = len(features[0])
    clean_x: list[list[float]] = []
    for row in features:
        if len(row) != d:
            raise ValueError("Invalid inconsistent feature dimensions")
        clean_x.append([_finite_float(x, "features") for x in row])
    bin_y = [1 if int(_finite_float(y, "labels")) else 0 for y in labels]
    return clean_x, bin_y


def detect_noisy_labels_confident_learning(
    features: Sequence[Sequence[float]], labels: Sequence[int], *, folds: int = 5, l2: float = 2.0
) -> tuple[list[bool], list[float]]:
    folds_i = _non_bool_int(folds, "folds")
    l2_f = _finite_float(l2, "l2")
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
    fold_ids = _stratified_fold_ids(bin_y, k)
    oof_p = [0.5] * n
    for f in range(k):
        tr_x = [clean_x[i] for i in range(n) if fold_ids[i] != f]
        tr_y = [bin_y[i] for i in range(n) if fold_ids[i] != f]
        theta = _fit_l2_logistic(tr_x, tr_y, l2_f)
        for i in range(n):
            if fold_ids[i] == f:
                oof_p[i] = _sigmoid(theta[0] + sum(t * x for t, x in zip(theta[1:], clean_x[i], strict=True)))
    pos_scores = [oof_p[i] for i in range(n) if bin_y[i] == 1]
    neg_scores = [1.0 - oof_p[i] for i in range(n) if bin_y[i] == 0]
    t_1, t_0 = sum(pos_scores) / len(pos_scores), sum(neg_scores) / len(neg_scores)
    self_conf = [oof_p[i] if bin_y[i] == 1 else 1.0 - oof_p[i] for i in range(n)]
    keep_mask = [
        not ((1.0 - p) >= t_0 and (p < t_1 or (1.0 - p) > p))
        if y == 1
        else not (p >= t_1 and ((1.0 - p) < t_0 or p > (1.0 - p)))
        for p, y in zip(oof_p, bin_y, strict=True)
    ]
    return keep_mask, self_conf


def apply_beta_calibration(raw_probs: Sequence[float], a: float, b: float, c: float) -> list[float]:
    a_f = _finite_float(a, "a")
    b_f = _finite_float(b, "b")
    c_f = _finite_float(c, "c")
    return [_sigmoid(a_f * math.log(cp := _clip_prob(p)) - b_f * math.log(1.0 - cp) + c_f) for p in raw_probs]


def _beta_nll(
    params: Sequence[float], lp: Sequence[float], l1p: Sequence[float], ys: Sequence[float], max_eta: float
) -> float:
    a, b, c, eta = params
    pen = (1e4 * a * a if a < 0.0 else 0.0) + (1e4 * b * b if b < 0.0 else 0.0)
    if eta < 0.0:
        pen += 1e4 * eta * eta
    elif eta > max_eta:
        pen += 1e4 * (eta - max_eta) ** 2
    a_c, b_c, eta_c = max(0.0, a), max(0.0, b), min(max_eta, max(0.0, eta))
    nll = 0.0
    for lpi, l1pi, y in zip(lp, l1p, ys, strict=True):
        q = _sigmoid(a_c * lpi - b_c * l1pi + c)
        q_obs = _clip_prob((1.0 - eta_c) * q + eta_c * (1.0 - q), 1e-12)
        nll -= y * math.log(q_obs) + (1.0 - y) * math.log(1.0 - q_obs)
    reg = 1e-3 * ((a_c - 1.0) ** 2 + (b_c - 1.0) ** 2 + c * c + eta_c * eta_c)
    return nll / len(ys) + reg + pen


def _nm_simplex_step(
    simplex: list[tuple[float, list[float]]],
    lp: Sequence[float],
    l1p: Sequence[float],
    ys: Sequence[float],
    max_eta: float,
) -> list[tuple[float, list[float]]]:
    dim = len(simplex) - 1
    centroid = [sum(simplex[i][1][j] for i in range(dim)) / dim for j in range(dim)]
    worst_val, worst_pt = simplex[-1]
    refl = [centroid[j] + (centroid[j] - worst_pt[j]) for j in range(dim)]
    f_refl = _beta_nll(refl, lp, l1p, ys, max_eta)
    if simplex[0][0] <= f_refl < simplex[-2][0]:
        simplex[-1] = (f_refl, refl)
        return simplex
    if f_refl < simplex[0][0]:
        exp_pt = [centroid[j] + 2.0 * (refl[j] - centroid[j]) for j in range(dim)]
        f_exp = _beta_nll(exp_pt, lp, l1p, ys, max_eta)
        simplex[-1] = (f_exp, exp_pt) if f_exp < f_refl else (f_refl, refl)
        return simplex
    contr = [centroid[j] + 0.5 * (worst_pt[j] - centroid[j]) for j in range(dim)]
    f_contr = _beta_nll(contr, lp, l1p, ys, max_eta)
    if f_contr < worst_val:
        simplex[-1] = (f_contr, contr)
        return simplex
    best_pt = simplex[0][1]
    return [simplex[0]] + [
        (
            _beta_nll(
                pt := [best_pt[j] + 0.5 * (simplex[i][1][j] - best_pt[j]) for j in range(dim)], lp, l1p, ys, max_eta
            ),
            pt,
        )
        for i in range(1, dim + 1)
    ]


def _run_beta_nelder_mead(
    start: Sequence[float], lp: Sequence[float], l1p: Sequence[float], ys: Sequence[float], max_eta: float
) -> tuple[float, list[float]]:
    steps = (0.5, 0.5, 0.5, max(0.05, 0.3 * max_eta))
    pts = [list(start)] + [[start[j] + (steps[j] if j == i else 0.0) for j in range(4)] for i in range(4)]
    simplex = [(_beta_nll(pt, lp, l1p, ys, max_eta), pt) for pt in pts]
    for _ in range(250):
        simplex.sort(key=lambda item: item[0])
        if simplex[-1][0] - simplex[0][0] < 1e-9:
            break
        simplex = _nm_simplex_step(simplex, lp, l1p, ys, max_eta)
    simplex.sort(key=lambda item: item[0])
    return simplex[0]


def fit_noise_aware_beta_calibration(
    raw_probs: Sequence[float], labels: Sequence[int], *, max_eta: float = 0.30
) -> tuple[float, float, float, float]:
    eta_f = _finite_float(max_eta, "max_eta")
    if len(raw_probs) != len(labels) or not (0.0 <= eta_f < 0.5):
        raise ValueError("raw_probs and labels must match in length and max_eta must lie in [0, 0.5)")
    if not raw_probs:
        return 1.0, 1.0, 0.0, 0.0
    clipped = [_clip_prob(p) for p in raw_probs]
    lp = [math.log(p) for p in clipped]
    l1p = [math.log(1.0 - p) for p in clipped]
    ys = [1.0 if int(_finite_float(y, "labels")) else 0.0 for y in labels]
    cand_a = _run_beta_nelder_mead((1.0, 1.0, 0.0, 0.0), lp, l1p, ys, eta_f)
    cand_b = _run_beta_nelder_mead((1.0, 1.0, 0.0, min(0.10, eta_f)), lp, l1p, ys, eta_f)
    _, best = cand_a if cand_a[0] <= cand_b[0] else cand_b
    return max(0.0, best[0]), max(0.0, best[1]), best[2], min(eta_f, max(0.0, best[3]))


def _binom_cdf_le(k: int, n: int, alpha: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    if k < 0:
        return 0.0
    la, l1a = math.log(alpha), math.log(1.0 - alpha)
    ln_fact_n = math.lgamma(n + 1)
    log_terms = [ln_fact_n - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * la + (n - j) * l1a for j in range(k + 1)]
    m_log = max(log_terms)
    return min(1.0, math.exp(m_log) * sum(math.exp(t - m_log) for t in log_terms))


def _kl_bernoulli(p: float, q: float) -> float:
    t1 = 0.0 if p <= 0.0 else p * math.log(p / q)
    t2 = 0.0 if p >= 1.0 else (1.0 - p) * math.log((1.0 - p) / (1.0 - q))
    return t1 + t2


def _weighted_hoeffding_p_value(m: int, w_sum: float, w_err: float, w_max: float, alpha: float) -> float:
    if m <= 0 or w_sum <= 0.0 or w_max <= 0.0 or (w_err / w_sum) >= alpha:
        return 1.0
    denom = m * w_max
    return min(1.0, math.exp(-m * _kl_bernoulli(w_err / denom, alpha * w_sum / denom)))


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


def _resolve_ltt_weights(
    weights: Sequence[float] | None, sample_weights: Sequence[float] | None, n_probs: int
) -> tuple[list[float] | None, bool]:
    if weights is not None and sample_weights is not None:
        raise ValueError("Specify only one of weights or sample_weights")
    raw = weights if weights is not None else sample_weights
    if raw is None:
        return None, True
    if len(raw) != n_probs:
        raise ValueError("weights and cal_probs must have equal length")
    if not raw:
        return [], True
    ws = [_finite_float(w, "weights") for w in raw]
    if any(w <= 0.0 for w in ws):
        raise ValueError("weights must be strictly positive")
    w0 = ws[0]
    return ws, all(abs(w - w0) <= 1e-9 * max(1.0, abs(w0)) for w in ws)


def _region_stats(pairs: Sequence[tuple[float, int, float]], tau: float) -> tuple[int, int, float, float, float]:
    m = k_err = 0
    w_sum = w_err = w_max = 0.0
    for p, y, w in pairs:
        if p >= tau:
            m += 1
            err = 1 - y
            k_err += err
            w_sum += w
            w_err += w * err
            if w > w_max:
                w_max = w
    return m, k_err, w_sum, w_err, w_max


def _fst_certify_upper(
    pairs: Sequence[tuple[float, int, float]], grid: Sequence[float], *, alpha: float, delta_half: float, uniform: bool
) -> list[float]:
    m_min = math.ceil(math.log(delta_half) / math.log(1.0 - alpha))
    certified: list[float] = []
    prev_m = 0
    for tau in grid:
        m, k_err, w_sum, w_err, w_max = _region_stats(pairs, tau)
        if m == 0:
            continue
        if not certified and (
            m < m_min if uniform else _weighted_hoeffding_p_value(m, w_sum, 0.0, w_max, alpha) > delta_half
        ):
            continue
        p_val = (
            _binom_cdf_le(k_err, m, alpha) if uniform else _weighted_hoeffding_p_value(m, w_sum, w_err, w_max, alpha)
        )
        if p_val > delta_half:
            break
        if m > prev_m:
            certified.append(tau)
            prev_m = m
    return certified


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
    labels: Sequence[int],
    *,
    alpha_fdr: float = 0.05,
    alpha_fnr: float = 0.05,
    delta: float = 0.05,
    grid_steps: int = 100,
    upper_grid: Sequence[float] | None = None,
    lower_grid: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
    sample_weights: Sequence[float] | None = None,
) -> tuple[float, float] | None:
    """Certify 3-zone (tau_lo, tau_hi) thresholds over full (0, 1) with optional importance weights."""
    a_fdr, a_fnr, d_val = _validate_ltt_args(len(cal_probs), len(labels), alpha_fdr, alpha_fnr, delta)
    up_grid = _resolve_ltt_grid(upper_grid, grid_steps, name="upper_grid")
    if lower_grid is not None:
        lo_dual_grid = tuple(
            sorted({1.0 - g for g in _resolve_ltt_grid(lower_grid, grid_steps, name="lower_grid")}, reverse=True)
        )
    elif upper_grid is not None:
        lo_dual_grid = up_grid
    else:
        lo_dual_grid = tuple(sorted({1.0 - g for g in up_grid}, reverse=True))
    ws, is_uniform = _resolve_ltt_weights(weights, sample_weights, len(cal_probs))
    pairs = [
        (
            min(1.0, max(0.0, _finite_float(p, "cal_probs"))),
            1 if int(_finite_float(y, "labels")) else 0,
            1.0 if ws is None else ws[i],
        )
        for i, (p, y) in enumerate(zip(cal_probs, labels, strict=True))
    ]
    if not pairs or ((a_fdr < 0.05 or a_fnr < 0.05) and len(pairs) < 1000):
        return None
    hi_prefix = _fst_certify_upper(pairs, up_grid, alpha=a_fdr, delta_half=d_val / 2.0, uniform=is_uniform)
    if not hi_prefix:
        return None
    dual_pairs = [(1.0 - p, 1 - y, w) for p, y, w in pairs]
    lo_dual_prefix = _fst_certify_upper(
        dual_pairs, lo_dual_grid, alpha=a_fnr, delta_half=d_val / 2.0, uniform=is_uniform
    )
    if not lo_dual_prefix:
        return None
    digits = 2 if (upper_grid is None and lower_grid is None and grid_steps == 100) else 12
    lo_prefix = [round(1.0 - tau_d, digits) for tau_d in lo_dual_prefix]
    return _select_non_crossing_pair(lo_prefix, hi_prefix)
