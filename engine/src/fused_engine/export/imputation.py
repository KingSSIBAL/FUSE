"""Posterior multiple imputation (MI) clustering in DuckDB SQL and Rubin's Rules pooling."""

from __future__ import annotations

import hashlib
import json
import math
import random
import uuid
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _clusters_uid_sql, _configured_source_canon_map
from fused_engine.storage.store import find_scored_source_for_con

from .clusters import _resolve_export_clusters_table, scored_pair_info
from .core import _resolve_lineage_model
from .survivorship import (
    _clusters_use_composite_keys,
    _enriched_clusters_relation,
    _resolve_survivorship_input_tables,
    _survivorship_meta_cols,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


_Z_975: float = 1.959963984540054


def _betacf(a: float, b: float, x: float) -> float:
    eps = 3e-15
    fpmin = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = fpmin if abs(d) < fpmin else d
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1.0 / (fpmin if abs(d) < fpmin else d)
        c = fpmin if abs(c) < fpmin else c
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        d = 1.0 / (fpmin if abs(d) < fpmin else d)
        c = fpmin if abs(c) < fpmin else c
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


_T_CRIT_MAX: float = 1e150


def _student_t_two_sided_tail(df: float, t: float) -> float:
    """Two-sided Student-t tail probability P(|T_df| >= t) without x-underflow for small df."""
    if t <= 0.0:
        return 1.0
    half_df = 0.5 * df
    if t > 1e6 and (t * t) > 1e12 * df:
        log_x = math.log(df) - 2.0 * math.log(t) - math.log1p(df / (t * t))
        log_p = math.lgamma(half_df + 0.5) - math.lgamma(half_df + 1.0) - 0.5 * math.log(math.pi) + half_df * log_x
        return min(1.0, math.exp(log_p)) if log_p < 0.0 else 1.0
    return _reg_inc_beta(half_df, 0.5, df / (df + t * t))


def _student_t_975(df: float | None) -> float:
    """Two-sided 95% Student-t critical value t_{0.975, df} for arbitrary positive float df."""
    if df is None or not math.isfinite(df) or df >= 1e7:
        return _Z_975
    if df <= 0.0:
        raise ValueError("df must be strictly positive")
    lo, hi = _Z_975, 2.0
    while hi < _T_CRIT_MAX and _student_t_two_sided_tail(df, hi) > 0.05:
        lo = hi
        hi = min(_T_CRIT_MAX, hi * 2.0)
    if _student_t_two_sided_tail(df, hi) > 0.05:
        return _T_CRIT_MAX
    log_lo, log_hi = math.log(lo), math.log(hi)
    for _ in range(64):
        log_mid = 0.5 * (log_lo + log_hi)
        if _student_t_two_sided_tail(df, math.exp(log_mid)) > 0.05:
            log_lo = log_mid
        else:
            log_hi = log_mid
    return math.exp(0.5 * (log_lo + log_hi))


def _validate_rubin_inputs(
    estimates: Sequence[float], within_variances: Sequence[float], df_com: float | None = None
) -> int:
    m = len(estimates)
    if m < 2:
        raise ValueError("At least 2 imputations are required for Rubin's Rules pooling.")
    if len(within_variances) != m:
        raise ValueError(f"estimates ({m}) and within_variances ({len(within_variances)}) must have equal length.")
    if any(isinstance(q, bool) or not math.isfinite(q) for q in estimates):
        raise ValueError("estimates must contain only finite numbers.")
    if any(isinstance(u, bool) or not math.isfinite(u) or u < 0.0 for u in within_variances):
        raise ValueError("within_variances must contain only finite non-negative numbers.")
    if df_com is not None and (isinstance(df_com, bool) or not math.isfinite(df_com) or df_com <= 0.0):
        raise ValueError("df_com must be a finite positive number.")
    return m


_SAFE_SQ_LIMIT: float = 6.7e153
_HARD_LINK_PROB: float = 1.0 - 1e-12
_GIBBS_SWEEPS: int = 25


def _safe_finite(val: float) -> float | None:
    return val if math.isfinite(val) else None


def _compute_rubin_df(m: int, has_between: bool, lam: float, df_com: float | None) -> float | None:
    df_old: float | None = None
    if has_between and (lam_sq := lam * lam) > 0.0:
        with suppress(OverflowError, ZeroDivisionError):
            cand = (m - 1) / lam_sq
            if math.isfinite(cand):
                df_old = cand
    if df_com is None:
        return df_old
    nu_obs = ((df_com + 1.0) / (df_com + 3.0)) * df_com * (1.0 - lam)
    if nu_obs <= 0.0:
        return min(df_old, df_com) if df_old is not None else df_com
    if df_old is None:
        return nu_obs
    return 1.0 / (1.0 / df_old + 1.0 / nu_obs)


def _rubin_between_stats(estimates: Sequence[float], q_bar: float, m: int) -> tuple[float, float, float]:
    half_diffs = [0.5 * q - 0.5 * q_bar for q in estimates]
    h_max = max(abs(d) for d in half_diffs)
    if h_max == 0.0:
        return 0.0, 0.0, 0.0
    scaled_ss = math.fsum((d / h_max) ** 2 for d in half_diffs)
    sd_half = h_max * math.sqrt(scaled_ss / (m - 1))
    b_var = 4.0 * sd_half * sd_half if sd_half <= _SAFE_SQ_LIMIT else float("inf")
    if b_var == 0.0:
        return 0.0, 0.0, 0.0
    return sd_half, b_var, (1.0 + 1.0 / m) * b_var


def pool_rubin_rules(
    estimates: Sequence[float], within_variances: Sequence[float], df_com: float | None = None
) -> dict[str, float | None]:
    """Pool M multiply-imputed estimates and within-imputation variances via Rubin (1987) / Barnard-Rubin (1999)."""
    m = _validate_rubin_inputs(estimates, within_variances, df_com)
    q_bar = math.fsum(q / m for q in estimates)
    u_bar = math.fsum(u / m for u in within_variances)
    sd_half, b_var_raw, bet_raw = _rubin_between_stats(estimates, q_bar, m)
    u_sd_half = 0.5 * math.sqrt(u_bar)
    bet_sd_half = sd_half * math.sqrt(1.0 + 1.0 / m)
    denom_half = math.hypot(u_sd_half, bet_sd_half)
    lam = 0.0 if denom_half == 0.0 else min(1.0, max(0.0, (bet_sd_half / denom_half) ** 2))
    df = _compute_rubin_df(m, sd_half > 0.0, lam, df_com)
    if sd_half == 0.0:
        r_m: float | None = 0.0
    elif u_sd_half > 0.0:
        ratio = bet_sd_half / u_sd_half
        r_m = _safe_finite(ratio * ratio) if ratio <= _SAFE_SQ_LIMIT else None
    else:
        r_m = None
    fmi = (
        0.0
        if denom_half == 0.0
        else (lam if df is None else min(1.0, max(0.0, lam + (2.0 * (1.0 - lam)) / (df + 3.0))))
    )
    se_raw = 2.0 * denom_half
    half_w = _student_t_975(df) * se_raw
    ci_lo = _safe_finite(q_bar - half_w) if math.isfinite(half_w) else None
    ci_hi = _safe_finite(q_bar + half_w) if math.isfinite(half_w) else None
    return {
        "q_bar": q_bar,
        "u_bar": u_bar,
        "b_var": _safe_finite(b_var_raw),
        "t_var": _safe_finite(u_bar + bet_raw),
        "se": _safe_finite(se_raw),
        "df": df,
        "r_m": r_m,
        "fmi": fmi,
        "ci_95_low": ci_lo,
        "ci_95_high": ci_hi,
    }


def _materialize_mi_edges_temp(
    cur: Any,
    store: Any,
    raw_mv: Any,
    use_comp: bool,
    uid_col: str,
    src_canon_map: Mapping[str, str] | None,
    nodes_tbl: str,
) -> str | None:
    scored_src = find_scored_source_for_con(cur, store, str(raw_mv) if raw_mv else None, fallback_any=not raw_mv)
    sp_info = scored_pair_info(
        cur, use_comp, scored_src=scored_src, preferred_uid=uid_col, source_canon_map=src_canon_map
    )
    if sp_info is None:
        return None
    p_cols, sp_ref, sp_l, sp_r = sp_info
    low = {c.lower(): c for c in p_cols}
    if "match_probability" in low:
        raw_expr = f"CAST(s.{su.escape_identifier(low['match_probability'])} AS DOUBLE)"
        prob_expr = f"LEAST(1.0, GREATEST(0.0, {raw_expr}))"
    elif "match_weight" in low:
        raw_expr = f"CAST(s.{su.escape_identifier(low['match_weight'])} AS DOUBLE)"
        prob_expr = f"(1.0 / (1.0 + POW(2.0, -LEAST(50.0, GREATEST(-50.0, {raw_expr})))))"
    else:
        return None
    edges_tbl = f"_fuse_mi_edges_{uuid.uuid4().hex[:8]}"
    q_edges, q_nodes = su.escape_identifier(edges_tbl), su.escape_identifier(nodes_tbl)
    cur.execute(
        f"CREATE OR REPLACE TEMP TABLE {q_edges} AS "  # noqa: S608
        f"SELECT LEAST({sp_l}, {sp_r}) AS u, GREATEST({sp_l}, {sp_r}) AS v, MAX({prob_expr})::DOUBLE AS prob "
        f"FROM {sp_ref} s "
        f"SEMI JOIN {q_nodes} n1 ON {sp_l} = n1.node "
        f"SEMI JOIN {q_nodes} n2 ON {sp_r} = n2.node "
        f"WHERE {sp_l} IS NOT NULL AND {sp_r} IS NOT NULL AND {sp_l} != {sp_r} "
        f"AND {raw_expr} IS NOT NULL AND isfinite({raw_expr}) AND {prob_expr} > 0.0 "
        f"GROUP BY 1, 2"
    )
    return edges_tbl


def _hook_connected_components_sql(cur: Any, esym_tbl: str, comp_tbl: str, hook_tbl: str) -> None:
    q_esym, q_comp, q_hook = (
        su.escape_identifier(esym_tbl),
        su.escape_identifier(comp_tbl),
        su.escape_identifier(hook_tbl),
    )
    cur.execute(f"CREATE OR REPLACE TEMP TABLE {q_comp} AS SELECT DISTINCT u AS node, u AS root FROM {q_esym}")  # noqa: S608
    if cur.execute(f"SELECT 1 FROM {q_comp} LIMIT 1").fetchone() is None:  # noqa: S608
        return
    while True:
        cur.execute(
            f"CREATE OR REPLACE TEMP TABLE {q_hook} AS "  # noqa: S608
            f"WITH edge_roots AS (SELECT c1.root AS r1, c2.root AS r2 FROM {q_esym} e JOIN {q_comp} c1 ON e.u = c1.node JOIN {q_comp} c2 ON e.v = c2.node WHERE c1.root != c2.root), "
            f"root_min AS (SELECT r1 AS r, MIN(LEAST(r1, r2)) AS new_r FROM edge_roots GROUP BY r1) "
            f"SELECT c.node, COALESCE(rm.new_r, c.root) AS root FROM {q_comp} c LEFT JOIN root_min rm ON c.root = rm.r"
        )
        if (
            cur.execute(
                f"SELECT 1 FROM {q_hook} h JOIN {q_comp} c ON h.node = c.node WHERE h.root != c.root LIMIT 1"  # noqa: S608
            ).fetchone()
            is None
        ):
            break
        cur.execute(
            f"CREATE OR REPLACE TEMP TABLE {q_comp} AS SELECT h.node, COALESCE(h2.root, h.root) AS root FROM {q_hook} h LEFT JOIN {q_hook} h2 ON h.root = h2.node"  # noqa: S608
        )


def _union_hard_link_groups(edges: Sequence[tuple[str, str, float]]) -> list[list[str]]:
    nodes = sorted({n for u, v, _ in edges for n in (u, v)})
    parent = {n: n for n in nodes}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v, p in edges:
        if p >= _HARD_LINK_PROB and (ru := _find(u)) != (rv := _find(v)):
            lo, hi = (ru, rv) if ru < rv else (rv, ru)
            parent[hi] = lo
    groups: dict[str, list[str]] = {}
    for n in nodes:
        groups.setdefault(_find(n), []).append(n)
    return [groups[k] for k in sorted(groups)]


def _contract_hard_links(
    edges: Sequence[tuple[str, str, float]],
) -> tuple[list[list[str]], list[dict[int, float]], list[dict[int, int]]]:
    super_nodes = _union_hard_link_groups(edges)
    idx_of = {n: i for i, grp in enumerate(super_nodes) for n in grp}
    m_sn = len(super_nodes)
    adj_w: list[dict[int, float]] = [{} for _ in range(m_sn)]
    adj_cnt: list[dict[int, int]] = [{} for _ in range(m_sn)]
    for u, v, p in edges:
        iu, iv = idx_of[u], idx_of[v]
        if iu == iv or p >= _HARD_LINK_PROB:
            continue
        p_cl = min(1.0 - 1e-12, max(1e-12, p))
        w = math.log(p_cl / (1.0 - p_cl))
        adj_w[iu][iv] = adj_w[iu].get(iv, 0.0) + w
        adj_w[iv][iu] = adj_w[iv].get(iu, 0.0) + w
        adj_cnt[iu][iv] = adj_cnt[iu].get(iv, 0) + 1
        adj_cnt[iv][iu] = adj_cnt[iv].get(iu, 0) + 1
    return super_nodes, adj_w, adj_cnt


def _gibbs_choose_cluster(
    u: int,
    sn_sz: Sequence[int],
    adj_w: Sequence[Mapping[int, float]],
    adj_cnt: Sequence[Mapping[int, int]],
    cid: Sequence[int],
    cluster_sz: Mapping[int, int],
    w0: float,
    rng: random.Random,
) -> tuple[str, Any]:
    cand_w: dict[int, float] = {}
    cand_c: dict[int, int] = {}
    for v, w in adj_w[u].items():
        cv = cid[v]
        cand_w[cv] = cand_w.get(cv, 0.0) + w
        cand_c[cv] = cand_c.get(cv, 0) + adj_cnt[u][v]
    cands: list[tuple[str, Any]] = []
    logits: list[float] = []
    su_n = sn_sz[u]
    for c, sc in cand_w.items():
        csz = cluster_sz[c]
        unobs = max(0, su_n * csz - cand_c[c])
        cands.append(("c", c))
        logits.append(sc + unobs * w0 + math.log(csz))
    non_nb: dict[int, list[int]] = {}
    for c, csz in cluster_sz.items():
        if c not in cand_w:
            non_nb.setdefault(csz, []).append(c)
    for csz, clist in non_nb.items():
        cands.append(("sz", clist))
        logits.append(su_n * csz * w0 + math.log(csz) + math.log(len(clist)))
    cands.append(("new", -1))
    logits.append(0.0)
    m_log = max(logits)
    ws = [math.exp(x - m_log) for x in logits]
    r = rng.random() * sum(ws)
    acc = 0.0
    for cand, wt in zip(cands, ws, strict=True):
        acc += wt
        if r <= acc:
            return cand
    return cands[-1]


def _gibbs_sample_component_partition(
    edges: Sequence[tuple[str, str, float]], seed_val: int, comp_root: str
) -> list[tuple[str, str]]:
    """Sample a valid transitive partition from the Ewens(alpha=1) + Pairwise Log-Odds Potts posterior."""
    super_nodes, adj_w, adj_cnt = _contract_hard_links(edges)
    m_sn = len(super_nodes)
    sn_sz = [len(grp) for grp in super_nodes]
    total_v = sum(sn_sz)
    if m_sn <= 1:
        grp = super_nodes[0]
        return [(n, grp[0]) for n in grp] if len(grp) > 1 else []
    digest = hashlib.blake2b(f"{int(seed_val)}:{comp_root}".encode(), digest_size=8).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    w0 = -math.log(float(max(total_v * total_v, 10)))
    cid = list(range(m_sn))
    cluster_sz: dict[int, int] = {i: sn_sz[i] for i in range(m_sn)}
    next_cid = m_sn
    order = list(range(m_sn))
    for _ in range(_GIBBS_SWEEPS):
        rng.shuffle(order)
        for u in order:
            old = cid[u]
            rem = cluster_sz[old] - sn_sz[u]
            if rem <= 0:
                del cluster_sz[old]
            else:
                cluster_sz[old] = rem
            tag, val = _gibbs_choose_cluster(u, sn_sz, adj_w, adj_cnt, cid, cluster_sz, w0, rng)
            if tag == "new":
                chosen = next_cid
                next_cid += 1
                cluster_sz[chosen] = sn_sz[u]
            else:
                chosen = rng.choice(val) if tag == "sz" else int(val)
                cluster_sz[chosen] += sn_sz[u]
            cid[u] = chosen
    by_c: dict[int, list[str]] = {}
    for i, c in enumerate(cid):
        by_c.setdefault(c, []).extend(super_nodes[i])
    return [(n, min(members)) for members in by_c.values() if len(members) > 1 for n in members]


def _run_mi_components_sql(
    cur: Any, edges_tbl: str | None, seed_val: int, comp_tbl: str, esym_tbl: str, hook_tbl: str
) -> None:
    q_comp, q_esym = su.escape_identifier(comp_tbl), su.escape_identifier(esym_tbl)
    if edges_tbl is None:
        cur.execute(f"CREATE OR REPLACE TEMP TABLE {q_comp} (node VARCHAR, root VARCHAR)")
        return
    q_edges = su.escape_identifier(edges_tbl)
    cur.execute(
        f"CREATE OR REPLACE TEMP TABLE {q_esym} AS "  # noqa: S608
        f"SELECT DISTINCT u, v FROM (SELECT u, v FROM {q_edges} UNION ALL SELECT v, u FROM {q_edges})"
    )
    _hook_connected_components_sql(cur, esym_tbl, comp_tbl, hook_tbl)
    if cur.execute(f"SELECT 1 FROM {q_comp} LIMIT 1").fetchone() is None:  # noqa: S608
        return
    # Classify components: size-2 pairs (exact double-hashed SQL Bernoulli), deterministic p==1 components, and stochastic >=3 components
    stoch_rows = cur.execute(
        f"WITH c_sz AS (SELECT root, COUNT(*)::BIGINT AS sz FROM {q_comp} GROUP BY root), "  # noqa: S608
        f"c_st AS (SELECT c.root, MIN(e.prob)::DOUBLE AS min_p FROM {q_edges} e JOIN {q_comp} c ON e.u = c.node GROUP BY c.root) "
        f"SELECT c.root, e.u, e.v, e.prob FROM {q_edges} e "
        f"JOIN {q_comp} c ON e.u = c.node "
        f"JOIN c_sz s ON c.root = s.root "
        f"JOIN c_st st ON c.root = st.root "
        f"WHERE s.sz >= 3 AND st.min_p < {_HARD_LINK_PROB!r} "
        f"ORDER BY c.root, e.u, e.v"
    ).fetchall()
    # Resolve size-2 pairs in pure SQL with double-hash (eliminates DuckDB hash(s,u,v) XOR-linearity) + keep deterministic >=3 components
    cur.execute(
        f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(hook_tbl)} AS "  # noqa: S608
        f"WITH c_sz AS (SELECT root, COUNT(*)::BIGINT AS sz FROM {q_comp} GROUP BY root), "
        f"c_st AS (SELECT c.root, MIN(e.prob)::DOUBLE AS min_p FROM {q_edges} e JOIN {q_comp} c ON e.u = c.node GROUP BY c.root), "
        f"det_ge3 AS (SELECT c.node, c.root FROM {q_comp} c JOIN c_sz s ON c.root = s.root JOIN c_st st ON c.root = st.root WHERE s.sz >= 3 AND st.min_p >= {_HARD_LINK_PROB!r}), "
        f"pair_hit AS ("
        f"SELECT e.u, e.v FROM {q_edges} e JOIN {q_comp} c ON e.u = c.node JOIN c_sz s ON c.root = s.root "
        f"WHERE s.sz = 2 AND ((hash(hash({int(seed_val)}::BIGINT, e.u, e.v)) >> 11)::DOUBLE / 9007199254740992.0) < e.prob"
        f") "
        f"SELECT node, root FROM det_ge3 "
        f"UNION ALL SELECT u AS node, u AS root FROM pair_hit "
        f"UNION ALL SELECT v AS node, u AS root FROM pair_hit"
    )
    cur.execute(f"CREATE OR REPLACE TEMP TABLE {q_comp} AS SELECT node, root FROM {su.escape_identifier(hook_tbl)}")  # noqa: S608
    if not stoch_rows:
        return
    by_comp: dict[str, list[tuple[str, str, float]]] = {}
    for comp_root, u, v, prob in stoch_rows:
        by_comp.setdefault(str(comp_root), []).append((str(u), str(v), float(prob)))
    out_nodes: list[str] = []
    out_roots: list[str] = []
    for comp_root in sorted(by_comp):
        for n, r in _gibbs_sample_component_partition(by_comp[comp_root], seed_val, comp_root):
            out_nodes.append(n)
            out_roots.append(r)
    if out_nodes:
        av = f"_fuse_mi_gb_{uuid.uuid4().hex[:8]}"
        cur.register(av, pa.Table.from_pydict({"node": out_nodes, "root": out_roots}))
        try:
            cur.execute(f"INSERT INTO {q_comp} SELECT node, root FROM {su.escape_identifier(av)}")  # noqa: S608
        finally:
            with suppress(Exception):
                cur.unregister(av)


def _mi_imputation_estimands_sql(cur: Any, comp_tbl: str, total_nodes: int) -> tuple[float, float, float, float, int]:
    if total_nodes == 0:
        return 0.0, 0.0, 0.0, 0.0, 0
    q_comp = su.escape_identifier(comp_tbl)
    row = cur.execute(
        f"WITH comp_sz AS (SELECT root, COUNT(*)::BIGINT AS sz FROM {q_comp} GROUP BY root), "  # noqa: S608
        f"agg AS (SELECT COUNT(*)::BIGINT AS k_act, COALESCE(SUM(sz), 0)::BIGINT AS n_act, ({total_nodes}::BIGINT - COALESCE(SUM(sz), 0)::BIGINT) + COUNT(*)::BIGINT AS k_tot FROM comp_sz) "
        f"SELECT a.k_tot, COALESCE(SUM(POW(cs.sz::DOUBLE - ({total_nodes}::DOUBLE / NULLIF(a.k_tot::DOUBLE, 0.0)), 2)), 0.0)::DOUBLE AS ss_act, ({total_nodes}::BIGINT - a.n_act)::BIGINT AS n_single "
        f"FROM agg a LEFT JOIN comp_sz cs ON TRUE GROUP BY a.k_tot, a.n_act"
    ).fetchone()
    k = int((row or [total_nodes, 0.0, total_nodes])[0] or total_nodes)
    ss_act = float((row or [total_nodes, 0.0, total_nodes])[1] or 0.0)
    n_single = int((row or [total_nodes, 0.0, total_nodes])[2] or 0)
    dup_rate = (total_nodes - k) / total_nodes
    mean_sz = total_nodes / k
    ss_total = ss_act + n_single * (1.0 - mean_sz) ** 2
    size_var = ss_total / (k * (k - 1)) if k > 1 else 0.0
    # Entity-level Delta-method variance of duplicate_rate = 1 - 1 / mean_sz: Var(g(S_bar)) = Var(S_bar) / S_bar^4
    dup_var = size_var / (mean_sz**4) if (k > 1 and mean_sz > 0.0) else 0.0
    return dup_rate, dup_var, mean_sz, size_var, k


def _write_rubin_pooled_sidecar(dest: Path, pooled_summary: Mapping[str, Any]) -> Path:
    sidecar = dest.with_name(f"{dest.name}.rubin_pooled.json")
    tmp = sidecar.with_name(f".{sidecar.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(dict(pooled_summary), indent=2, allow_nan=False), encoding="utf-8")
        su.replace_atomic(tmp, sidecar)
        return sidecar
    except Exception:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _mi_join_projection_sql(cols: Sequence[str], uid_col: str, attr_cols: Sequence[str]) -> tuple[str, list[str]]:
    src_col = next((c for c in cols if c.lower() == "source_dataset"), None)
    parts = [f"CAST(c.{su.escape_identifier(uid_col)} AS VARCHAR) AS unique_id"]
    out_names = ["unique_id"]
    if src_col is not None:
        parts.append(f"c.{su.escape_identifier(src_col)}")
        out_names.append(src_col)
    for c in attr_cols:
        parts.append(f"c.{su.escape_identifier(c)}")
        out_names.append(c)
    return ", ".join(parts), out_names


def _run_posterior_mi_loop(
    cur: Any,
    base_tbl: str,
    edges_tbl: str | None,
    out_names: Sequence[str],
    total_nodes: int,
    m_imputations: int,
    seed: int,
) -> tuple[str, dict[str, Any]]:
    tok = uuid.uuid4().hex[:8]
    tmp_tbl, comp_tbl, esym_tbl, hook_tbl = (
        f"_fuse_mi_{tok}",
        f"_fuse_mi_comp_{tok}",
        f"_fuse_mi_esym_{tok}",
        f"_fuse_mi_hook_{tok}",
    )
    q_tmp, q_base, q_comp = (
        su.escape_identifier(tmp_tbl),
        su.escape_identifier(base_tbl),
        su.escape_identifier(comp_tbl),
    )
    b_proj = ", ".join(f"b.{su.escape_identifier(c)}" for c in out_names)
    cur.execute(
        f"CREATE OR REPLACE TEMP TABLE {q_tmp} AS SELECT 0::INT AS imputation_id, NULL::VARCHAR AS cluster_id, {b_proj} FROM {q_base} b WHERE FALSE"  # noqa: S608
    )
    dup_est, dup_var, sz_est, sz_var, k_counts = (
        list[float](),
        list[float](),
        list[float](),
        list[float](),
        list[int](),
    )
    try:
        for m in range(1, m_imputations + 1):
            _run_mi_components_sql(cur, edges_tbl, seed + m, comp_tbl, esym_tbl, hook_tbl)
            d_est, d_v, s_est, s_v, k_cnt = _mi_imputation_estimands_sql(cur, comp_tbl, total_nodes)
            dup_est.append(d_est)
            dup_var.append(d_v)
            sz_est.append(s_est)
            sz_var.append(s_v)
            k_counts.append(k_cnt)
            pfx = su.sql_str(f"mi_{m:02d}_")
            cur.execute(
                f"INSERT INTO {q_tmp} SELECT {m}::INT AS imputation_id, {pfx} || COALESCE(comp.root, b.__mi_uid) AS cluster_id, {b_proj} FROM {q_base} b LEFT JOIN {q_comp} comp ON b.__mi_uid = comp.node"  # noqa: S608
            )
    finally:
        for t in (comp_tbl, esym_tbl, hook_tbl):
            with suppress(Exception):
                su.drop_rel(cur, t)
    mean_k = sum(k_counts) / len(k_counts) if k_counts else 0.0
    sz_df_com = float(mean_k - 1.0) if mean_k > 1.0 else None
    dup_pooled = pool_rubin_rules(dup_est, dup_var, df_com=sz_df_com)
    if dup_pooled["ci_95_low"] is not None:
        dup_pooled["ci_95_low"] = max(0.0, dup_pooled["ci_95_low"])
    if dup_pooled["ci_95_high"] is not None:
        dup_pooled["ci_95_high"] = min(1.0, dup_pooled["ci_95_high"])
    pooled = {
        "m_imputations": m_imputations,
        "seed": seed,
        "duplicate_rate": dup_pooled,
        "mean_cluster_size": pool_rubin_rules(sz_est, sz_var, df_com=sz_df_com),
    }
    return tmp_tbl, pooled


def _materialize_posterior_mi_temp(
    cur: Any, store: Any, raw_mv: Any, m_imputations: int
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    if m_imputations < 2:
        raise ValueError("mi_imputations must be at least 2 for Rubin's Rules pooling.")
    tbl = _resolve_export_clusters_table(cur, str(raw_mv) if raw_mv else None)
    if tbl is None:
        raise ValueError("No clusters table available for posterior MI export.")
    cfg = store.read_config() if store is not None else {}
    mv_seed, _ = _resolve_lineage_model(store, raw_mv)
    seed = su.resolve_project_seed(cfg, mv_seed)
    raw_cols = su.describe_cols(cur, tbl)
    scored_src = find_scored_source_for_con(cur, store, str(raw_mv) if raw_mv else None, fallback_any=not raw_mv)
    tok = uuid.uuid4().hex[:8]
    base_tbl, nodes_tbl = f"_fuse_mi_base_{tok}", f"_fuse_mi_nodes_{tok}"
    edges_tbl: str | None = None
    try:
        with _enriched_clusters_relation(cur, store, tbl, cfg, raw_mv) as (eff_tbl, uid_col):
            use_comp = _clusters_use_composite_keys(
                cur, tbl, cfg, scored_src, _resolve_survivorship_input_tables(cur, cfg), uid_col
            )
            src_canon_map = _configured_source_canon_map(cfg) if use_comp else None
            uid_expr = _clusters_uid_sql(
                {c.lower() for c in raw_cols},
                alias="c",
                is_ms=use_comp,
                source_canon_map=src_canon_map,
                lower_pfx=True,
                uid_col=uid_col,
            )
            eff_cols = su.describe_cols(cur, eff_tbl)
            attr_cols = [c for c in eff_cols if c.lower() not in _survivorship_meta_cols(uid_col)]
            c_proj, out_names = _mi_join_projection_sql(eff_cols, uid_col, attr_cols)
            cur.execute(
                f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(base_tbl)} AS SELECT {uid_expr} AS __mi_uid, {c_proj} FROM {su.escape_identifier(eff_tbl)} c WHERE {uid_expr} IS NOT NULL"  # noqa: S608
            )
        cur.execute(
            f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(nodes_tbl)} AS SELECT DISTINCT __mi_uid AS node FROM {su.escape_identifier(base_tbl)}"  # noqa: S608
        )
        n_row = cur.execute(f"SELECT COUNT(*) FROM {su.escape_identifier(nodes_tbl)}").fetchone()  # noqa: S608
        total_nodes = int((n_row or [0])[0] or 0)
        edges_tbl = _materialize_mi_edges_temp(cur, store, raw_mv, use_comp, uid_col, src_canon_map, nodes_tbl)
        tmp_tbl, pooled = _run_posterior_mi_loop(cur, base_tbl, edges_tbl, out_names, total_nodes, m_imputations, seed)
    finally:
        for t in (edges_tbl, nodes_tbl, base_tbl):
            if t is not None:
                with suppress(Exception):
                    su.drop_rel(cur, t)
    meta = {"export_type": "posterior_mi", "mi_imputations": m_imputations, "rubin_pooled_estimates": pooled}
    return tmp_tbl, pooled, meta
