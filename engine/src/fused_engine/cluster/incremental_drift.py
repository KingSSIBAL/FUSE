"""Cluster ID stability, Sequential E-C2ST drift monitor, and online EM updates (Stack E)."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fused_engine.sqlutil import clamp_prob as _clamp_prob
from fused_engine.sqlutil import finite_float as _finite_float
from fused_engine.sqlutil import non_bool_int as _non_bool_int
from fused_engine.sqlutil import sigmoid as _sigmoid

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from collections.abc import Set as AbstractSet
    from typing import Any

_PROB_EPS: float = 1e-6
_MAX_STD_FEAT: float = 1e6


def _cluster_overlaps(members: AbstractSet[str], member_to_old: Mapping[str, list[int]]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for member in members:
        for old_i in member_to_old.get(member, ()):
            counts[old_i] = counts.get(old_i, 0) + 1
    return counts


def _bipartite_overlap_edges(
    old_clusters: Mapping[str, set[str]], old_ids: Sequence[str], new_clusters: Sequence[set[str]]
) -> list[tuple[int, int, float]]:
    member_to_old: dict[str, list[int]] = {}
    for i, cid in enumerate(old_ids):
        for member in old_clusters[cid]:
            member_to_old.setdefault(member, []).append(i)
    edges: list[tuple[int, int, float]] = []
    for j, members in enumerate(new_clusters):
        for old_i, ov in sorted(_cluster_overlaps(members, member_to_old).items()):
            edges.append((old_i, j, float(ov)))
    return edges


def _decompose_bipartite_components(
    edges: Sequence[tuple[int, int, float]], n_old: int
) -> list[list[tuple[int, int, float]]]:
    adj: dict[int, list[int]] = {}
    for eid, (old_i, new_j, _) in enumerate(edges):
        adj.setdefault(old_i, []).append(eid)
        adj.setdefault(n_old + new_j, []).append(eid)
    seen_nodes: set[int] = set()
    seen_edges: set[int] = set()
    comps: list[list[tuple[int, int, float]]] = []
    for start in sorted(adj):
        if start in seen_nodes:
            continue
        seen_nodes.add(start)
        q: deque[int] = deque([start])
        comp_eids: list[int] = []
        while q:
            u = q.popleft()
            for eid in adj[u]:
                if eid not in seen_edges:
                    seen_edges.add(eid)
                    comp_eids.append(eid)
                oi, nj, _ = edges[eid]
                nbr = (n_old + nj) if u == oi else oi
                if nbr not in seen_nodes:
                    seen_nodes.add(nbr)
                    q.append(nbr)
        comps.append([edges[eid] for eid in sorted(comp_eids)])
    return comps


def _greedy_match_component(
    comp_edges: Sequence[tuple[int, int, float]], old_ids: Sequence[str], result: list[str | None]
) -> None:
    used_old: set[int] = set()
    used_new: set[int] = set()
    for old_i, new_j, _ in sorted(comp_edges, key=lambda e: (-e[2], e[0], e[1])):
        if old_i not in used_old and new_j not in used_new:
            used_old.add(old_i)
            used_new.add(new_j)
            result[new_j] = old_ids[old_i]


def _solve_hungarian_component(
    comp_edges: Sequence[tuple[int, int, float]],
    old_ids: Sequence[str],
    result: list[str | None],
    *,
    max_component_size: int,
) -> None:
    if len(comp_edges) == 1:
        oi, nj, _ = comp_edges[0]
        result[nj] = old_ids[oi]
        return
    old_nodes = sorted({oi for oi, _, _ in comp_edges})
    new_nodes = sorted({nj for _, nj, _ in comp_edges})
    n_o = len(old_nodes)
    n_n = len(new_nodes)
    if n_o + n_n > max_component_size:
        # shortcut: greedy max-overlap fallback when a connected component exceeds max_component_size, raise cap if >10k-cluster mega-splits need exact O(V^3) Hungarian
        _greedy_match_component(comp_edges, old_ids, result)
        return
    import igraph as ig  # type: ignore[import-untyped]

    old_map = {oi: idx for idx, oi in enumerate(old_nodes)}
    new_map = {nj: n_o + idx for idx, nj in enumerate(new_nodes)}
    local_edges = [(old_map[oi], new_map[nj]) for oi, nj, _ in comp_edges]
    local_weights = [w for _, _, w in comp_edges]
    graph = ig.Graph.Bipartite([0] * n_o + [1] * n_n, local_edges)
    matching = graph.maximum_bipartite_matching(weights=local_weights)
    for edge in matching.edges():
        u, v = int(edge.source), int(edge.target)
        lo, ln = (u, v - n_o) if u < n_o else (v, u - n_o)
        result[new_nodes[ln]] = old_ids[old_nodes[lo]]


def _canonical_new_order(new_clusters: Sequence[set[str]]) -> list[int]:
    return sorted(range(len(new_clusters)), key=lambda j: (tuple(sorted(new_clusters[j])), j))


def match_cluster_ids_hungarian(
    old_clusters: Mapping[str, set[str]], new_clusters: Sequence[set[str]], *, max_component_size: int = 10_000
) -> list[str | None]:
    """Match new clusters to prior cluster IDs via component-wise exact maximum-overlap bipartite matching."""
    if _non_bool_int(max_component_size, "max_component_size") < 2:
        raise ValueError("max_component_size must be >= 2")
    n_new = len(new_clusters)
    if not old_clusters or n_new == 0:
        return [None] * n_new
    old_ids = sorted(old_clusters)
    order = _canonical_new_order(new_clusters)
    edges = _bipartite_overlap_edges(old_clusters, old_ids, [new_clusters[j] for j in order])
    canon_res: list[str | None] = [None] * n_new
    for comp_edges in _decompose_bipartite_components(edges, len(old_ids)):
        _solve_hungarian_component(comp_edges, old_ids, canon_res, max_component_size=max_component_size)
    result: list[str | None] = [None] * n_new
    for canon_j, orig_j in enumerate(order):
        result[orig_j] = canon_res[canon_j]
    return result


def _clean_vector(row: Sequence[float], dim: int, name: str = "vector") -> list[float]:
    if len(row) != dim:
        raise ValueError(f"Expected vector of dimension {dim}, got {len(row)}")
    return [_finite_float(x, name) for x in row]


def _ref_moments(vectors: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    if not vectors or not vectors[0]:
        raise ValueError("reference_vectors must be non-empty")
    n = len(vectors)
    d = len(vectors[0])
    cleaned = [_clean_vector(row, d, "reference_vectors") for row in vectors]
    means = [math.fsum(row[j] / n for row in cleaned) for j in range(d)]
    scales: list[float] = []
    for j in range(d):
        m_j = means[j]
        max_dev = max((abs(row[j] - m_j) for row in cleaned), default=0.0)
        if not math.isfinite(max_dev):
            max_dev = max(abs(row[j]) for row in cleaned) or 1.0
        if max_dev <= _PROB_EPS:
            scales.append(1.0)
            continue
        scaled_sq = math.fsum(((row[j] / max_dev) - (m_j / max_dev)) ** 2 for row in cleaned)
        std = max_dev * math.sqrt(scaled_sq / n)
        scales.append(std if math.isfinite(std) and std > _PROB_EPS else 1.0)
    return means, scales


def _standardize_component(val: float, mean: float, scale: float) -> float:
    diff = val - mean
    if not math.isfinite(diff):
        return _MAX_STD_FEAT if val >= mean else -_MAX_STD_FEAT
    z = diff / scale
    if not math.isfinite(z) or abs(z) > _MAX_STD_FEAT:
        return math.copysign(_MAX_STD_FEAT, z if z != 0.0 else diff)
    return z


def _logistic_step(
    samples: Sequence[tuple[list[float], float]], theta: list[float], bias: float, l2_reg: float, lr: float
) -> tuple[list[float], float]:
    n = float(len(samples))
    d = len(theta)
    grad_w = [0.0] * d
    grad_b = 0.0
    for vec, label in samples:
        pred = _sigmoid(bias + sum(w * x for w, x in zip(theta, vec, strict=True)))
        err = pred - label
        grad_b += err
        for j in range(d):
            grad_w[j] += err * vec[j]
    new_theta = [theta[j] - lr * (grad_w[j] / n + l2_reg * theta[j]) for j in range(d)]
    return new_theta, bias - lr * (grad_b / n)


def _fit_logistic_l2(
    x_pos: Sequence[list[float]], x_neg: Sequence[list[float]], *, l2_reg: float, lr: float = 0.5, epochs: int = 30
) -> tuple[list[float], float]:
    samples = [(v, 1.0) for v in x_pos] + [(v, 0.0) for v in x_neg]
    theta = [0.0] * len(samples[0][0])
    bias = 0.0
    mean_sq = math.fsum(math.fsum(x * x for x in v) for v, _ in samples) / len(samples)
    # Upper bound on Hessian max eigenvalue guarantees monotone L2-logistic GD convergence for all l2_reg >= 0.
    lip = 0.25 * (mean_sq + 1.0) + l2_reg
    eff_lr = min(lr, 1.0 / lip) if math.isfinite(lip) and lip > 0.0 else (0.0 if lip > 0.0 else lr)
    for _ in range(epochs):
        theta, bias = _logistic_step(samples, theta, bias, l2_reg, eff_lr)
    return theta, bias


def _binomial_log_e_value(k: int, n: int, alternatives: Sequence[float]) -> float:
    if n <= 0:
        return 0.0
    log_terms = [k * math.log(2.0 * q) + (n - k) * math.log(2.0 * (1.0 - q)) for q in alternatives]
    m_log = max(log_terms)
    return m_log + math.log(sum(math.exp(t - m_log) for t in log_terms)) - math.log(len(log_terms))


def _binomial_e_value(k: int, n: int, alternatives: Sequence[float]) -> float:
    return math.exp(min(_binomial_log_e_value(k, n, alternatives), 700.0))


def _validate_ec2st_params(
    alpha: float, alternatives: Sequence[float], l2_reg: float, max_reference_size: int
) -> tuple[float, tuple[float, ...], float, int]:
    alpha_f = _finite_float(alpha, "alpha")
    if not (0.0 < alpha_f < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if not alternatives:
        raise ValueError("alternatives must contain accuracies in (0.5, 1)")
    alts = tuple(_finite_float(q, "alternatives") for q in alternatives)
    if any(not (0.5 < q < 1.0) for q in alts):
        raise ValueError("alternatives must contain accuracies in (0.5, 1)")
    l2_f = _finite_float(l2_reg, "l2_reg")
    if l2_f < 0.0:
        raise ValueError("l2_reg must be >= 0")
    cap = _non_bool_int(max_reference_size, "max_reference_size")
    if cap < 2:
        raise ValueError("max_reference_size must be >= 2")
    return alpha_f, alts, l2_f, cap


def _reservoir_sample_reference(
    reference_vectors: Iterable[Sequence[float]], cap: int, rng: random.Random
) -> tuple[list[list[float]], int]:
    it = iter(reference_vectors)
    first = next(it, None)
    if first is None or not first:
        raise ValueError("reference_vectors must be non-empty")
    d = len(first)
    reservoir: list[list[float]] = [_clean_vector(first, d, "reference_vectors")]
    for idx, row in enumerate(it, start=1):
        clean = _clean_vector(row, d, "reference_vectors")
        if idx < cap:
            reservoir.append(clean)
        else:
            pick = rng.randint(0, idx)
            if pick < cap:
                reservoir[pick] = clean
    return reservoir, d


@dataclass(frozen=True, slots=True)
class DriftMonitorStep:
    """Result of one Sequential E-C2ST update step."""

    step: int
    e_value: float
    wealth: float
    accuracy: float
    alarmed: bool


class SequentialEC2STMonitor:
    """Pure-Python online L2-regularized logistic e-process monitor over gamma_* vectors.

    Recommended ``len(reference_vectors) >= 100`` so train/eval halves remain representative.
    """

    def __init__(
        self,
        reference_vectors: Iterable[Sequence[float]],
        *,
        feature_names: Sequence[str] | None = None,
        alpha: float = 0.05,
        alternatives: Sequence[float] = (0.55, 0.60, 0.65),
        l2_reg: float = 0.1,
        seed: int = 42,
        max_reference_size: int = 10_000,
        split_reference: bool = True,
    ) -> None:
        alpha_f, alts, l2_f, cap = _validate_ec2st_params(alpha, alternatives, l2_reg, max_reference_size)
        seed_i = _non_bool_int(seed, "seed")
        self._rng = random.Random(seed_i)
        raw_ref, d = _reservoir_sample_reference(reference_vectors, cap, self._rng)
        names = tuple(feature_names) if feature_names is not None else tuple(f"gamma_{i}" for i in range(d))
        if len(names) != d:
            raise ValueError("feature_names length must match vector dimension")
        self._dim = d
        self.feature_names = names
        if split_reference and len(raw_ref) >= 2:
            self._rng.shuffle(raw_ref)
            mid = len(raw_ref) // 2
            raw_eval, raw_train = raw_ref[:mid], raw_ref[mid:]
        else:
            raw_eval, raw_train = [], raw_ref
        self._means, self._scales = _ref_moments(raw_train)
        self._raw_ref_train: list[list[float]] = raw_train
        self._raw_ref_eval: list[list[float]] = raw_eval
        self._ref_eval = [self._standardize(row) for row in raw_eval]
        self._ref_train = [self._standardize(row) for row in raw_train]
        self._eval_cursor: int = 0
        self._alternatives = alts
        self._l2_reg = l2_f
        self._log_alarm_threshold: float = -math.log(alpha_f)
        self.alarm_threshold: float = 1.0 / alpha_f
        self.log_wealth: float = 0.0
        self.wealth: float = 1.0
        self.alarmed: bool = False
        self.steps: int = 0
        self.theta: list[float] = [0.0] * d
        self.bias: float = 0.0
        self._fitted: bool = False

    def _standardize(self, vec: Sequence[float]) -> list[float]:
        clean = _clean_vector(vec, self._dim, "vector")
        return [_standardize_component(clean[j], self._means[j], self._scales[j]) for j in range(self._dim)]

    def _sample_ref_slice(self, pool: Sequence[list[float]], n: int) -> list[list[float]]:
        if n <= len(pool):
            return self._rng.sample(pool, n)
        return self._rng.choices(pool, k=n)

    @property
    def pool_exhausted(self) -> bool:
        """Return True once the finite internal eval reference pool has been exhausted."""
        return self._eval_cursor >= len(self._ref_eval)

    def export_state(self) -> dict[str, Any]:
        """Serialize classifier, scaler, and cursor state for cross-batch persistence."""
        return {
            "theta": [float(w) for w in self.theta],
            "bias": float(self.bias),
            "means": [float(m) for m in self._means],
            "scales": [float(s) for s in self._scales],
            "eval_cursor": int(self._eval_cursor),
            "fitted": bool(self._fitted),
            "steps": int(self.steps),
            "log_wealth": float(self.log_wealth),
            "alarmed": bool(self.alarmed),
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Restore serialized classifier, scaler, and cursor state."""
        theta = _clean_vector(state["theta"], self._dim, "theta")
        means = _clean_vector(state["means"], self._dim, "means")
        scales = _clean_vector(state["scales"], self._dim, "scales")
        if any(s <= 0.0 for s in scales):
            raise ValueError("scales must be strictly positive")
        bias = _finite_float(state["bias"], "bias")
        cursor = _non_bool_int(state.get("eval_cursor", 0), "eval_cursor")
        if cursor < 0:
            raise ValueError("eval_cursor must be >= 0")
        self.theta, self.bias = theta, bias
        self._means, self._scales = means, scales
        self._ref_train = [self._standardize(row) for row in self._raw_ref_train]
        self._ref_eval = [self._standardize(row) for row in self._raw_ref_eval]
        self._eval_cursor = min(cursor, len(self._ref_eval))
        self._fitted = bool(state.get("fitted", True))
        if "steps" in state:
            self.steps = _non_bool_int(state["steps"], "steps")
        if "log_wealth" in state:
            self.log_wealth = _finite_float(state["log_wealth"], "log_wealth")
            self.wealth = math.exp(min(self.log_wealth, 700.0))
        if "alarmed" in state:
            self.alarmed = bool(state["alarmed"])

    def _consume_eval_slice(self, n: int) -> list[list[float]]:
        avail = len(self._ref_eval) - self._eval_cursor
        if avail <= 0 or n <= 0:
            return []
        take = min(n, avail)
        out = self._ref_eval[self._eval_cursor : self._eval_cursor + take]
        self._eval_cursor += take
        return out

    def _resolve_eval_ref(self, m: int, fresh_reference_vectors: Sequence[Sequence[float]] | None) -> list[list[float]]:
        if fresh_reference_vectors is None:
            return self._consume_eval_slice(m)
        if len(fresh_reference_vectors) < m:
            raise ValueError("fresh_reference_vectors must have at least len(batch_vectors) vectors")
        return [self._standardize(fresh_reference_vectors[i]) for i in range(m)]

    def _score(self, vec: Sequence[float]) -> float:
        return self.bias + sum(w * x for w, x in zip(self.theta, vec, strict=True))

    def _eval_pairwise(self, batch_std: Sequence[list[float]], ref_std: Sequence[list[float]]) -> int:
        wins = 0
        for xb, xr in zip(batch_std, ref_std, strict=True):
            diff = self._score(xb) - self._score(xr)
            if diff > 0.0 or (diff == 0.0 and self._rng.random() < 0.5):
                wins += 1
        return wins

    def _evaluate_and_update_wealth(
        self, batch_std: Sequence[list[float]], eval_ref: Sequence[list[float]]
    ) -> tuple[float, float]:
        k = min(len(batch_std), len(eval_ref))
        if k <= 0:
            return 1.0, 0.5
        eval_batch = batch_std if k == len(batch_std) else self._rng.sample(batch_std, k)
        wins = self._eval_pairwise(eval_batch, eval_ref[:k])
        log_e = _binomial_log_e_value(wins, k, self._alternatives)
        self.log_wealth += log_e
        self.wealth = math.exp(min(self.log_wealth, 700.0))
        if self.log_wealth >= self._log_alarm_threshold - 1e-12:
            self.alarmed = True
        return math.exp(min(log_e, 700.0)), wins / k

    def step_disjoint(
        self, batch_vectors: Sequence[Sequence[float]], eval_ref_vectors: Sequence[Sequence[float]]
    ) -> DriftMonitorStep:
        """Evaluate predictable classifier against an externally sliced disjoint reference pool, then refit."""
        if not batch_vectors:
            for row in eval_ref_vectors:
                self._standardize(row)
            return DriftMonitorStep(
                step=self.steps, e_value=1.0, wealth=self.wealth, accuracy=0.5, alarmed=self.alarmed
            )
        batch_std = [self._standardize(row) for row in batch_vectors]
        ref_std = [self._standardize(row) for row in eval_ref_vectors]
        e_val, acc = self._evaluate_and_update_wealth(batch_std, ref_std) if self._fitted else (1.0, 0.5)
        self.theta, self.bias = _fit_logistic_l2(
            batch_std, self._sample_ref_slice(self._ref_train, len(batch_std)), l2_reg=self._l2_reg
        )
        self._fitted = True
        self.steps += 1
        return DriftMonitorStep(step=self.steps, e_value=e_val, wealth=self.wealth, accuracy=acc, alarmed=self.alarmed)

    def update(
        self,
        batch_vectors: Sequence[Sequence[float]],
        *,
        fresh_reference_vectors: Sequence[Sequence[float]] | None = None,
    ) -> DriftMonitorStep:
        """Evaluate predictable classifier on batch vs disjoint/fresh reference slice, then refit."""
        if not batch_vectors:
            if fresh_reference_vectors is not None:
                for row in fresh_reference_vectors:
                    self._standardize(row)
            return DriftMonitorStep(
                step=self.steps, e_value=1.0, wealth=self.wealth, accuracy=0.5, alarmed=self.alarmed
            )
        batch_std = [self._standardize(row) for row in batch_vectors]
        m = len(batch_std)
        if self._fitted:
            eval_ref = self._resolve_eval_ref(m, fresh_reference_vectors)
            e_val, acc = self._evaluate_and_update_wealth(batch_std, eval_ref)
        else:
            if fresh_reference_vectors is not None:
                self._resolve_eval_ref(m, fresh_reference_vectors)
            e_val, acc = 1.0, 0.5
        self.theta, self.bias = _fit_logistic_l2(
            batch_std, self._sample_ref_slice(self._ref_train, m), l2_reg=self._l2_reg
        )
        self._fitted = True
        self.steps += 1
        return DriftMonitorStep(step=self.steps, e_value=e_val, wealth=self.wealth, accuracy=acc, alarmed=self.alarmed)

    def top_drift_features(self, k: int = 2) -> list[tuple[str, float]]:
        """Return top-k (feature_name, |theta|) pairs sorted by descending |theta|."""
        k_i = _non_bool_int(k, "k")
        ranked = sorted(
            ((name, abs(w)) for name, w in zip(self.feature_names, self.theta, strict=True)),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[: max(0, k_i)]


def update_online_em_m_gated(
    m_hat: float,
    obs_rate: float,
    step: int,
    *,
    shock_threshold: float = 0.25,
    eta_floor: float = 0.0,
    alpha_decay: float = 0.6,
    consecutive_shocks: int = 0,
    shock_patience: int = 3,
) -> tuple[float, bool]:
    """Cappe-Moulines gated stochastic approximation update for m-probabilities."""
    m_f = _finite_float(m_hat, "m_hat")
    obs_f = _finite_float(obs_rate, "obs_rate")
    step_i = _non_bool_int(step, "step")
    shock_f = _finite_float(shock_threshold, "shock_threshold")
    floor_f = _finite_float(eta_floor, "eta_floor")
    decay_f = _finite_float(alpha_decay, "alpha_decay")
    streak_i = _non_bool_int(consecutive_shocks, "consecutive_shocks")
    patience_i = _non_bool_int(shock_patience, "shock_patience")
    if shock_f < 0.0 or not (0.0 <= floor_f <= 1.0) or decay_f < 0.0 or streak_i < 0 or patience_i < 1:
        raise ValueError(
            "shock_threshold >= 0, eta_floor in [0, 1], alpha_decay >= 0, consecutive_shocks >= 0, and shock_patience >= 1 are required"
        )
    if abs(obs_f - m_f) >= shock_f and (streak_i + 1) < patience_i:
        return _clamp_prob(m_f), False
    eta = min(1.0, max((max(step_i, 0) + 2) ** (-decay_f), floor_f))
    m_new = (1.0 - eta) * m_f + eta * obs_f
    return _clamp_prob(m_new), True


def compute_prior_shift_bits(
    n_base: int,
    n_curr: int,
    *,
    prior_match_prob: float | None = None,
    link_only: bool = False,
    n_base_other: int | None = None,
    n_curr_other: int | None = None,
) -> float:
    """Compute Fellegi-Sunter prior log-odds shift in bits for dedupe or 2-source link_only."""
    b_i = _non_bool_int(n_base, "n_base")
    c_i = _non_bool_int(n_curr, "n_curr")
    if b_i <= 0 or c_i <= 0:
        return 0.0
    if link_only and n_base_other is not None and n_curr_other is not None:
        bo_i = _non_bool_int(n_base_other, "n_base_other")
        co_i = _non_bool_int(n_curr_other, "n_curr_other")
        if bo_i <= 0 or co_i <= 0:
            return 0.0
        ratio = max(b_i, bo_i) / max(c_i, co_i)
    else:
        ratio = b_i / c_i
    if prior_match_prob is None:
        return math.log2(ratio)
    p0 = _finite_float(prior_match_prob, "prior_match_prob")
    if not (0.0 < p0 < 1.0):
        raise ValueError("prior_match_prob must lie in (0, 1)")
    p1 = _clamp_prob(p0 * ratio)
    return math.log2((p1 * (1.0 - p0)) / (p0 * (1.0 - p1)))
