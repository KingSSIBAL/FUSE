"""Blocking rule AST validation (P-11), candidate pair counting, and block skew diagnostics."""

from __future__ import annotations

import contextlib
import hashlib
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Literal, NamedTuple

import sqlglot
from sqlglot import exp as e

from fused_engine import sqlutil as su
from fused_engine.splink_layer.settings import _filter_branch_arrays, _infer_explode_arrays, _pos_single_afn
from fused_engine.splink_layer.training import chart_comparisons_from_records, compute_splink_n_largest_blocks, count_splink_comparisons_from_blocking_rules
from fused_engine.storage.models import BlockingCache

split_top_level_or_rules = su.split_top_level_or_rules
validate_arrays_to_explode = su.validate_arrays_to_explode
_BAD = (e.Drop, e.Create, e.Insert, e.Delete, e.Update, e.Alter, e.Command, e.Select)
_BOTH = {frozenset({"l"}), frozenset({"r"})}
_KEYS = ("rule_sql", "blocking_rule_sql", "blocking_rule", "sql_condition", "rule", "sql", "_engine_sql")


class ComparisonCountResult(NamedTuple):
    rule_id: str
    rule_sql: str
    pair_count: int
    cumulative_pair_count: int


class BlockSkewResult(NamedTuple):
    block_key: str
    block_size: int


def _norm_ast(ast: Any, known: set[str] | None = None) -> Any:
    def _fix_col(n: Any) -> Any:
        if not isinstance(n, e.Column) or n.table or not n.name.lower().endswith(("_l", "_r")):
            return n
        if known and n.name.lower() in known:
            return n
        return e.Column(this=e.to_identifier(n.name[:-2]), table=e.to_identifier(n.name.lower()[-1]))

    with contextlib.suppress(Exception):
        parsed = sqlglot.parse_one(ast, read="duckdb") if isinstance(ast, str) else ast
        return parsed.transform(_fix_col)
    return None


def _sides(n: Any) -> frozenset[str]:
    return frozenset(t for c in n.find_all(e.Column) if (t := (c.table or "").lower()) in ("l", "r"))


def _is_list_intersect_fn(n: Any) -> bool:
    return isinstance(n, e.Func) and (n.name.lower() in ("array_intersect", "list_intersect") or n.sql_name().lower() == "array_intersect")


def _has_bare_list_intersect(ast: Any) -> bool:
    for fn in ast.find_all(e.Func):
        if _is_list_intersect_fn(fn):
            cur, p = fn, fn.parent
            while isinstance(p, e.Paren):
                cur, p = p, p.parent
            if p is None or isinstance(p, (e.And, e.Or, e.Not, e.Xor)) or (isinstance(p, e.If) and p.this is cur):
                return True
    return False


def _fmt_side_expr(node: Any, qual: str | None = None) -> str:
    def _tr(c: Any) -> Any:
        if not isinstance(c, e.Column):
            return c
        return e.Column(this=e.to_identifier(c.name, quoted=True), table=e.to_identifier(qual)) if qual else e.column(c.name, quoted=True)

    return str(node.copy().transform(_tr).sql("duckdb", identify=True))


def _leaf_equi_lr(n: Any, explode: set[str] | None = None) -> tuple[list[Any], list[Any]] | None:
    u = n.unnest() if hasattr(n, "unnest") else n
    if (
        isinstance(u, (e.EQ, e.NullSafeEQ))
        and {_sides(u.left), _sides(u.right)} == _BOTH
        and not u.left.find(e.EQ, e.NEQ, e.GT, e.GTE, e.LT, e.LTE, e.NullSafeEQ, e.Is, e.And, e.Or, e.Not)
        and not u.right.find(e.EQ, e.NEQ, e.GT, e.GTE, e.LT, e.LTE, e.NullSafeEQ, e.Is, e.And, e.Or, e.Not)
    ):
        le, re_ = (u.left, u.right) if _sides(u.left) == {"l"} else (u.right, u.left)
        return [le], [re_]
    if (
        (fn := _pos_single_afn(u)) is not None
        and not (fn is u and _is_list_intersect_fn(fn))
        and len(args := list(fn.iter_expressions())) == 2
        and {_sides(args[0]), _sides(args[1])} == _BOTH
        and (explode is None or any(x.name.lower() in explode for x in fn.find_all(e.Column) if _sides(x)))
    ):
        lc = [x for x in fn.find_all(e.Column) if "l" in _sides(x)]
        rc = [x for x in fn.find_all(e.Column) if "r" in _sides(x)]
        return lc, rc
    return None


def _equi_keys(b: Any, explode: set[str] | None = None) -> list[str]:
    n = b.unnest() if hasattr(b, "unnest") else b
    if isinstance(n, e.And):
        return list(dict.fromkeys(_equi_keys(n.left, explode) + _equi_keys(n.right, explode)))
    if isinstance(n, e.Or):
        lk, rk = _equi_keys(n.left, explode), _equi_keys(n.right, explode)
        return list(dict.fromkeys(lk + rk)) if (lk and rk) else []
    if isinstance(n, e.Not) or (lr := _leaf_equi_lr(n, explode)) is None:
        return []
    return list(dict.fromkeys(_fmt_side_expr(x) for x in lr[0]))


def validate_blocking_sql(sql_str: str, dialect: str = "duckdb", known_columns: Any = None) -> str:
    s, body = sql_str.strip(), sql_str.strip().rstrip(";")
    if not s or ";" in body or any(t in s for t in ("--", "/*", "*/")) or su.PROHIBITED_FILE_FUNC_PATTERN.search(s):
        raise ValueError("Invalid, multi-statement, or prohibited SQL in blocking rule")
    if dialect == "duckdb":
        su.validate_where_clause(body)
    try:
        stmts = [p for p in sqlglot.parse(body, read=dialect) if p is not None]
    except Exception as pe:
        raise ValueError(f"Invalid SQL syntax in blocking rule: {pe}") from pe
    if len(stmts) != 1 or stmts[0].find(e.AggFunc, e.Window, e.ByteString) or any(stmts[0].find(t) for t in _BAD):
        raise ValueError("DDL, DML, SELECT, aggregates, and window functions are forbidden in blocking rules")
    ast = _norm_ast(stmts[0], {c.lower() for c in known_columns} if known_columns else None)
    if ast is None:
        raise ValueError("Invalid SQL in blocking rule")
    if not _equi_keys(ast):
        raise ValueError("BLOCKING_NO_EQUI_JOIN: Blocking rule requires an equi-join anchor")
    if _has_bare_list_intersect(ast):
        raise ValueError("array_intersect and list_intersect require an explicit length comparison")
    return str(ast.sql(dialect=dialect))


def is_rule_enabled(r: Any) -> bool:
    return (r.get("enabled") if isinstance(r, dict) else getattr(r, "enabled", True)) is not False


def extract_rule_sql(r: Any) -> str:
    if isinstance(r, str):
        return r
    for k in _KEYS:
        v = r.get(k) if isinstance(r, dict) else getattr(r, k, None)
        if isinstance(v, str) and v:
            return v
    if not isinstance(r, dict) and callable(get_rule := getattr(r, "get_blocking_rule", None)):
        with contextlib.suppress(Exception):
            if isinstance(v := getattr(get_rule("duckdb"), "blocking_rule_sql", None), str) and v:
                return v
    return "" if isinstance(r, dict) else str(r)


def _raw_rule_arrays(r: Any) -> list[str] | None:
    raw = r.get("arrays_to_explode") if isinstance(r, dict) else getattr(r, "arrays_to_explode", None)
    return validate_arrays_to_explode(raw)


def extract_rule_arrays(r: Any) -> list[str]:
    return _raw_rule_arrays(r) or []


def filter_branch_arrays(branch_sql: str, arrays_to_explode: list[str] | None, dialect: str = "duckdb") -> list[str] | None:
    if (validated := validate_arrays_to_explode(arrays_to_explode)) is None:
        return None
    return [str(c) for c in _filter_branch_arrays(_norm_ast(branch_sql), branch_sql, dialect, validated)]


def expand_blocking_rule(r: Any) -> list[Any]:
    if not is_rule_enabled(r) or not (sq := extract_rule_sql(r).strip()):
        return []
    arr = _raw_rule_arrays(r)
    kept = [b for b in split_top_level_or_rules(sq) if b]
    multi = len(kept) > 1
    out: list[Any] = []
    for b in kept:
        ast = _norm_ast(b)
        b_arr = _filter_branch_arrays(ast, b, "duckdb", arr) if (multi and arr is not None) else arr
        if b_arr is None or (multi and bool(arr) and b_arr == [] and _infer_explode_arrays(ast if ast is not None else b) is None):
            out.append(b)
        else:
            out.append({"blocking_rule": b, "arrays_to_explode": b_arr})
    return out


def filter_rules_for_tables(con: Any, tables: Any, rules: list[Any]) -> list[Any]:
    avail: set[str] = set()
    for t in tables:
        with contextlib.suppress(Exception):
            avail |= {c.lower() for c in su.describe_cols(con, t) if c}
    if not avail or not rules:
        return rules
    ok = [r for r in rules if not (a := _norm_ast(extract_rule_sql(r), avail)) or {c.name.lower() for c in a.find_all(e.Column) if len(_sides(c)) == 1} <= avail]
    return ok or rules


def _tables(con: Any, tbls: Any) -> list[str]:
    ns = [tbls] if isinstance(tbls, str) else list(tbls.values() if isinstance(tbls, dict) else tbls)
    if not ns:
        raise ValueError("input_tables must not be empty")
    for t in ns:
        try:
            con.execute(f"SELECT 1 FROM {su.escape_identifier(t)} LIMIT 0")
        except Exception as err:
            raise ValueError(f"Table '{t}' does not exist: {err}") from err
    return ns


def _resolve_count_uid(con: Any, targets: list[str], lt: Any, raw_uid: Any, cfg_map: Mapping[str, Any] | None) -> str:
    uid_col = str(raw_uid) if raw_uid else su.resolve_unique_id_col(con, targets[0], cfg_map)
    if len(targets) <= 1 or su.normalize_link_mode(lt) in ("dedupe", "dedupe_only"):
        return uid_col
    t_cols = [{c.lower() for c in su.describe_cols(con, t)} for t in targets]
    if raw_uid:
        return uid_col if all(uid_col.lower() in cs for cs in t_cols) else "__fuse_uid"
    t_uids = [su.resolve_unique_id_col(con, t, cfg_map) for t in targets]
    src_uids = [s.get("unique_id_col") for s in (cfg_map.get("sources") or ()) if isinstance(s, Mapping)] if cfg_map else []
    top_uids = [cfg_map.get("unique_id_column_name")] if cfg_map else []
    cfg_uids = {u.strip().lower() for u in (*top_uids, *src_uids) if isinstance(u, str) and u.strip()}
    is_id_like = uid_col.lower() in {"unique_id", "id", "uid", "__row", "rec_id", "record_id", "pk"} or uid_col.lower().endswith(("_id", "_uid", "_key", "_pk"))
    if len({u.lower() for u in t_uids}) == 1 and (uid_col.lower() in cfg_uids or is_id_like) and all(uid_col.lower() in cs for cs in t_cols):
        return uid_col
    return "__fuse_uid"


def _normalize_blocking_rules(rules: Any) -> list[tuple[str, str, str, Any, str]]:
    norm: list[tuple[str, str, str, Any, str]] = []
    for i, r in enumerate(rules):
        raw_id = r.get("id") if isinstance(r, dict) else getattr(r, "id", None)
        rid = str(raw_id or f"rule_{i + 1}")
        bs = expand_blocking_rule(r)
        if not bs:
            continue
        for j, b in enumerate(bs, start=1):
            d = extract_rule_sql(b)
            ast_node = _norm_ast(d)
            es = str(ast_node.sql("duckdb")) if ast_node else d
            arr = _raw_rule_arrays(b)
            srule: Any = {"blocking_rule": es, "arrays_to_explode": arr} if arr is not None else es
            fp = f"{es}|arr={','.join(arr)}" if arr is not None else es
            norm.append((f"{rid}_{j}" if len(bs) > 1 else rid, d, es, srule, fp))
    return norm


def _lookup_blocking_cache(store: Any, hashes: list[str]) -> dict[int, int]:
    if store is None:
        return {}
    hit: dict[int, int] = {}
    with contextlib.suppress(Exception), store.uow() as u:
        for i, h in enumerate(hashes):
            if (cached := u.get(BlockingCache, h)) is not None:
                hit[i] = int(cached.est_pairs)
    return hit


def _persist_blocking_cache(store: Any, rows: list[BlockingCache]) -> None:
    if not rows or store is None:
        return
    with contextlib.suppress(Exception), store.uow() as u:
        for row in rows:
            if (existing := u.get(BlockingCache, row.rule_hash)) is not None:
                existing.est_pairs = row.est_pairs
            else:
                u.merge(row)


def _resolve_cfg_map(cfg: Any, store: Any) -> Mapping[str, Any] | None:
    if cfg is None and store is not None and callable(getattr(store, "read_config", None)):
        with contextlib.suppress(Exception):
            cfg = store.read_config()
    return cfg if isinstance(cfg, Mapping) else None


def total_pairs_from_counts(cnts: Sequence[int], link_type: str = "dedupe_only") -> int:
    tot = sum(cnts)
    lt = su.normalize_link_mode(link_type)
    if lt in ("link", "link_only"):
        return max(0, (tot * tot - sum(c * c for c in cnts)) // 2) if len(cnts) >= 2 else 0
    return max(0, tot * (tot - 1) // 2)


def compute_total_possible_pairs(con: Any, input_tables: Any, link_type: str = "dedupe_only", store: Any = None) -> int:
    tbls = _tables(con, input_tables)
    lt = su.normalize_link_mode(link_type)
    targets = tbls if lt not in ("dedupe", "dedupe_only") and len(tbls) > 1 else [tbls[0]]
    return total_pairs_from_counts([su.count_table_rows(con, t, store) for t in targets], lt)


def _clamp_est(val: int, cap: int | None) -> int:
    return min(val, cap) if cap is not None else val


def _prepare_count_ctx(con: Any, input_tables: Any, rules: Any, kw: Mapping[str, Any]) -> dict[str, Any]:
    tbls = _tables(con, input_tables)
    prop = kw.get("record_sample_proportion")
    lt = su.normalize_link_mode(kw.get("link_type"))
    store = kw.get("store")
    seed = su.resolve_project_seed(_resolve_cfg_map(kw.get("cfg"), store), kw.get("seed"))
    if prop is not None and not (0.0 < prop <= 1.0):
        raise ValueError(f"record_sample_proportion out of (0, 1]: {prop}")
    prop = prop if (prop and prop < 1.0) else None
    norm = _normalize_blocking_rules(rules)
    all_targets = tbls if lt not in ("dedupe", "dedupe_only") and len(tbls) > 1 else [tbls[0]]
    cnts = [su.count_table_rows(con, t, store) for t in all_targets]
    tot = sum(cnts)
    max_pairs = total_pairs_from_counts(cnts, lt)
    non_empty = [t for t, c in zip(all_targets, cnts, strict=True) if c > 0]
    targets = non_empty or all_targets
    if len(norm) > 1 and (kp := set(filter_rules_for_tables(con, targets, [x[2] for x in norm]))):
        norm = [x for x in norm if x[2] in kp] or norm
    return {"norm": norm, "all_targets": all_targets, "targets": targets, "tot": tot, "max_pairs": max_pairs, "non_empty": non_empty, "lt": lt, "prop": prop, "seed": seed, "store": store}


def _count_kwargs(ctx: Mapping[str, Any], con: Any, raw_cfg: Any, raw_uid: Any) -> dict[str, Any]:
    cfg_map = _resolve_cfg_map(raw_cfg, ctx["store"])
    uid_col = _resolve_count_uid(con, ctx["targets"], ctx["lt"], raw_uid, cfg_map)
    prop = ctx["prop"]
    eff_prop = 1.0 if (prop is None or ctx["tot"] < 2_000) else float(prop)
    return {"link_type": ctx["lt"], "unique_id_col": uid_col, "cfg": cfg_map, "record_sample_proportion": eff_prop}


def _run_count_queries(con: Any, ctx: Mapping[str, Any], norm: list[tuple[str, str, str, Any, str]], hs: list[str], hit: dict[int, int], pfx: str, ckw: Mapping[str, Any]) -> tuple[list[ComparisonCountResult], list[dict[str, Any]]]:
    fn = count_splink_comparisons_from_blocking_rules
    cap = int(ctx["max_pairs"]) if float(ckw["record_sample_proportion"]) < 1.0 else None
    crecs = fn(con, ctx["targets"], [sr for _, _, _, sr, _ in norm], **ckw)
    res: list[ComparisonCountResult] = []
    wr: list[BlockingCache] = []
    for i, (rid, rsql, _esql, srule, fp) in enumerate(norm):
        rec = crecs[i] if i < len(crecs) else {}
        cum = _clamp_est(max(0, int(rec.get("cumulative_comparison_count") or 0)), cap)
        if i not in hit:
            d0 = rec if i == 0 else (fn(con, ctx["targets"], [srule], **ckw) or [{}])[0]
            k = "marginal_comparison_count" if i == 0 else "cumulative_comparison_count"
            hit[i] = _clamp_est(max(0, int(d0.get(k, cum if i == 0 else 0) or 0)), cap)
            wr.append(BlockingCache(rule_hash=hs[i], input_fingerprint=f"{pfx}|{fp}", est_pairs=hit[i]))
        res.append(ComparisonCountResult(rid, rsql, _clamp_est(hit[i], cap), cum))
    _persist_blocking_cache(ctx["store"], wr)
    return res, crecs


def count_or_rule_union(con: Any, input_tables: Any, branches: Sequence[Any], **kw: Any) -> int:
    ctx = _prepare_count_ctx(con, input_tables, branches, kw)
    norm = ctx["norm"]
    if not norm or not ctx["tot"] or (ctx["lt"] in ("link", "link_only") and len(ctx["non_empty"]) < 2):
        return 0
    ckw = _count_kwargs(ctx, con, kw.get("cfg"), kw.get("unique_id_col"))
    cap = int(ctx["max_pairs"]) if float(ckw["record_sample_proportion"]) < 1.0 else None
    pfx = f"{','.join(ctx['all_targets'])}|{ctx['lt']}|{ctx['prop']}|{ctx['seed']}|{ctx['tot']}"
    fp = "||OR||".join(x[4] for x in norm)
    h = hashlib.sha256(f"{pfx}|{fp}".encode()).hexdigest()
    if 0 in (hit := _lookup_blocking_cache(ctx["store"], [h])):
        return _clamp_est(hit[0], cap)
    crecs = count_splink_comparisons_from_blocking_rules(con, ctx["targets"], [sr for _, _, _, sr, _ in norm], **ckw)
    est = _clamp_est(max(0, int((crecs[-1] if crecs else {}).get("cumulative_comparison_count") or 0)), cap)
    _persist_blocking_cache(ctx["store"], [BlockingCache(rule_hash=h, input_fingerprint=f"{pfx}|{fp}", est_pairs=est)])
    return est


def count_comparisons_with_records(con: Any, input_tables: Any, rules: Any, **kw: Any) -> tuple[list[ComparisonCountResult], list[dict[str, Any]] | None, int, float]:
    ctx = _prepare_count_ctx(con, input_tables, rules, kw)
    norm, lt, tot, non_empty = ctx["norm"], ctx["lt"], ctx["tot"], ctx["non_empty"]
    if not norm:
        return [], None, 0, 1.0
    if not tot or (lt in ("link", "link_only") and len(non_empty) < 2):
        return [ComparisonCountResult(i, s, 0, 0) for i, s, _, _, _ in norm], None, 0, 1.0
    pfx = f"{','.join(ctx['all_targets'])}|{lt}|{ctx['prop']}|{ctx['seed']}|{tot}"
    hs = [hashlib.sha256(f"{pfx}|{fp}".encode()).hexdigest() for _, _, _, _, fp in norm]
    hit = _lookup_blocking_cache(ctx["store"], hs)
    ckw = _count_kwargs(ctx, con, kw.get("cfg"), kw.get("unique_id_col"))
    eff_prop = float(ckw["record_sample_proportion"])
    cap = int(ctx["max_pairs"]) if eff_prop < 1.0 else None
    if len(norm) == 1 and 0 in hit:
        clamped = _clamp_est(hit[0], cap)
        return [ComparisonCountResult(norm[0][0], norm[0][1], clamped, clamped)], None, tot, eff_prop
    res, crecs = _run_count_queries(con, ctx, norm, hs, hit, pfx, ckw)
    return res, crecs, tot, eff_prop


def count_comparisons(con: Any, input_tables: Any, rules: Any, **kw: Any) -> list[ComparisonCountResult]:
    res, _, _, _ = count_comparisons_with_records(con, input_tables, rules, **kw)
    return res


def build_blocking_chart_spec_from_counts(counts: Sequence[ComparisonCountResult], *, total_possible_pairs: int, record_sample_proportion: float = 1.0, raw_records: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any] | None:
    if not counts or total_possible_pairs <= 0:
        return None
    if raw_records and len(raw_records) == len(counts):
        return chart_comparisons_from_records(raw_records)
    records: list[dict[str, Any]] = []
    prev_cum = 0
    for idx, item in enumerate(counts):
        cum = max(prev_cum, int(item.cumulative_pair_count))
        records.append(
            {
                "blocking_rule": item.rule_sql,
                "marginal_comparison_count": max(0, cum - prev_cum),
                "cumulative_comparison_count": cum,
                "total_possible_comparison_count": int(total_possible_pairs),
                "match_key": idx,
                "record_sample_proportion": float(record_sample_proportion),
                "is_estimate": float(record_sample_proportion) < 1.0,
            }
        )
        prev_cum = cum
    return chart_comparisons_from_records(records)


def _expr_valid_sql(node: Any, qual: str | None, avail: set[str] | None) -> str:
    cols = {c.name.lower() for c in node.find_all(e.Column) if _sides(c)}
    if not cols or (avail is not None and not (cols <= avail)):
        return ""
    k = _fmt_side_expr(node, qual)
    return f"({k} IS NOT NULL AND CAST({k} AS VARCHAR) NOT IN ('NULL','null','None',''))"


def _tree_skew_where(b: Any, explode: set[str] | None, side: str | None, qual: str | None, avail: set[str] | None) -> str:
    n = b.unnest() if hasattr(b, "unnest") else b
    if isinstance(n, e.And):
        ps = list(dict.fromkeys(p for x in (n.left, n.right) if (p := _tree_skew_where(x, explode, side, qual, avail))))
        return " AND ".join(ps)
    if isinstance(n, e.Or):
        if not (_equi_keys(n.left, explode) and _equi_keys(n.right, explode)):
            return ""
        ps = list(dict.fromkeys(p for x in (n.left, n.right) if (p := _tree_skew_where(x, explode, side, qual, avail))))
        return ps[0] if len(ps) == 1 else (f"({' OR '.join(ps)})" if ps else "")
    if isinstance(n, e.Not) or (lr := _leaf_equi_lr(n, explode)) is None:
        return ""
    cands = lr[0] if side == "l" else (lr[1] if side == "r" else [*lr[0], *lr[1]])
    ps = list(dict.fromkeys(p for x in cands if (p := _expr_valid_sql(x, qual, avail))))
    return ps[0] if len(ps) == 1 else (f"({' OR '.join(ps)})" if ps else "")


def _build_skew_where(tree: Any, exp_set: set[str], targets: str | list[str], lt: str, t_cols: list[set[str]]) -> str | list[str]:
    if isinstance(targets, list) and len(targets) >= 3:
        return [_tree_skew_where(tree, exp_set, None, None, tc) for tc in t_cols]
    if isinstance(targets, list) and len(targets) == 2:
        two_link = lt in ("link", "link_only")
        wl = _tree_skew_where(tree, exp_set, "l" if two_link else None, "l", t_cols[0])
        wr = _tree_skew_where(tree, exp_set, "r" if two_link else None, "r", t_cols[1])
        return " AND ".join(w for w in (wl, wr) if w)
    return _tree_skew_where(tree, exp_set, None, None, t_cols[0])


def _run_skew_blocks(con: Any, targets: str | list[str], wv: str | list[str], norm_sql: str, n_keys: int, **kw: Any) -> list[tuple[str, int]]:
    if isinstance(wv, str):
        return compute_splink_n_largest_blocks(con, targets, norm_sql, wv, n_keys, **kw)
    tbl_list = [targets] if isinstance(targets, str) else targets
    raw, tok, views, run_tbls = getattr(con, "_raw", con), uuid.uuid4().hex[:8], list[str](), list[str]()
    try:
        for i, (t, w) in enumerate(zip(tbl_list, wv, strict=True)):
            if w:
                v = f"_fuse_skw_{i}_{tok}"
                raw.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(v)} AS {su.project_select_sql(raw, t)} WHERE {w}")
                views.append(v)
                run_tbls.append(v)
            else:
                run_tbls.append(t)
        return compute_splink_n_largest_blocks(con, run_tbls, norm_sql, "", n_keys, **kw)
    finally:
        for v in views:
            su.drop_rel(raw, v)


def detect_block_skew(con: Any, input_tables: Any, rule: Any, limit: int = 10, link_type: str = "link_and_dedupe") -> list[BlockSkewResult]:
    if limit <= 0 or not is_rule_enabled(rule):
        return []
    tbls, lt = _tables(con, input_tables), su.normalize_link_mode(link_type)
    if lt in ("link", "link_only") and len(tbls) < 2:
        return []
    targets: str | list[str] = tbls if (len(tbls) > 1 and lt not in ("dedupe", "dedupe_only")) else tbls[0]
    if not (branches := expand_blocking_rule(rule)):
        raise ValueError(f"Blocking rule '{extract_rule_sql(rule)}' is invalid or lacks an equi-join predicate")
    t_cols = [{c.lower() for c in su.describe_cols(con, t)} for t in ([targets] if isinstance(targets, str) else targets)]
    out: list[BlockSkewResult] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for branch in branches:
        bsql = extract_rule_sql(branch)
        if not (tree := _norm_ast(bsql)) or _has_bare_list_intersect(tree):
            raise ValueError(f"Blocking rule '{bsql}' is invalid or lacks an equi-join predicate")
        raw = _raw_rule_arrays(branch)
        arr = filter_branch_arrays(bsql, raw if raw is not None else _infer_explode_arrays(tree)) or []
        exp_set = {su.unquote_identifier(str(c)).lower() for c in arr}
        if not (keys := _equi_keys(tree, exp_set)):
            raise ValueError(f"Blocking rule '{bsql}' is invalid or lacks an equi-join predicate")
        norm_sql = str(tree.sql("duckdb"))
        sig = (norm_sql, tuple(arr))
        if sig in seen:
            continue
        seen.add(sig)
        wv = _build_skew_where(tree, exp_set, targets, lt, t_cols)
        rows = _run_skew_blocks(con, targets, wv, norm_sql, len(keys), n_largest=limit, arrays_to_explode=arr, link_type=lt)
        out.extend(BlockSkewResult(k, sz) for k, sz in rows)
    return sorted(out, key=lambda r: (-r.block_size, r.block_key))[:limit]


MetaBlockingMode = Literal["arcs_rcnp", "cbs_cnp"]


class MetaBlockingResult(NamedTuple):
    pair_count: int
    output_table: str
    mode: MetaBlockingMode
    sql: str


def _validate_metablocking_params(mode: str, k: object, max_block_size: object) -> MetaBlockingMode:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")
    if isinstance(max_block_size, bool) or not isinstance(max_block_size, int) or max_block_size < 2:
        raise ValueError(f"max_block_size must be an integer >= 2, got {max_block_size!r}")
    if mode == "arcs_rcnp":
        return "arcs_rcnp"
    if mode == "cbs_cnp":
        return "cbs_cnp"
    raise ValueError(f"Unsupported meta-blocking mode {mode!r}; expected 'arcs_rcnp' or 'cbs_cnp'")


def _build_exact_rule_selects(q_tbl: str, q_uid: str, exact_key_rules: Sequence[str] | None) -> list[str]:
    if not exact_key_rules:
        return []
    selects: list[str] = []
    for raw_rule in exact_key_rules:
        for branch in split_top_level_or_rules(raw_rule):
            validated = validate_blocking_sql(branch, dialect="duckdb")
            selects.append(f"SELECT l.{q_uid} AS unique_id_l, r.{q_uid} AS unique_id_r FROM {q_tbl} AS l INNER JOIN {q_tbl} AS r ON ({validated}) AND l.{q_uid} < r.{q_uid}")
    return selects


def build_arcs_metablocking_sql(
    input_table: str, block_columns: Sequence[str], *, unique_id_col: str = "unique_id", mode: MetaBlockingMode = "arcs_rcnp", k: int = 15, max_block_size: int = 400, exact_key_rules: Sequence[str] | None = None
) -> str:
    """Build spillable DuckDB SQL for ARCS RCNP or CBS CNP pre-Splink meta-blocking."""
    valid_mode = _validate_metablocking_params(mode, k, max_block_size)
    q_tbl = su.escape_identifier(input_table)
    q_uid = su.escape_identifier(unique_id_col)
    q_cols = [su.escape_identifier(c) for c in dict.fromkeys(block_columns)]
    exact_selects = _build_exact_rule_selects(q_tbl, q_uid, exact_key_rules)
    if not q_cols and not exact_selects:
        raise ValueError("At least one block_column or exact_key_rule is required")
    if not q_cols:
        return "\nUNION\n".join(exact_selects)

    block_unions = "\n    UNION ALL\n    ".join(
        f"SELECT DISTINCT {idx} AS _b_rule, CAST({q_col} AS VARCHAR) AS _b_key, {q_uid} AS _uid FROM {q_tbl} WHERE {q_col} IS NOT NULL AND TRIM(CAST({q_col} AS VARCHAR)) <> ''" for idx, q_col in enumerate(q_cols)
    )
    weight_expr = "SUM(1.0 / (CAST(l.sz AS DOUBLE) * (l.sz - 1) / 2.0)) AS arcs" if valid_mode == "arcs_rcnp" else "COUNT(*) AS arcs"
    pruned_select = "SELECT unique_id_l, unique_id_r FROM _mb_topk GROUP BY unique_id_l, unique_id_r HAVING COUNT(*) = 2" if valid_mode == "arcs_rcnp" else "SELECT DISTINCT unique_id_l, unique_id_r FROM _mb_topk"
    cte_sql = (
        "WITH _mb_blocks AS (\n"
        f"    {block_unions}\n"
        "),\n"
        "_mb_valid_blocks AS (\n"
        "    SELECT _b_rule, _b_key, COUNT(*) AS sz\n"
        "    FROM _mb_blocks\n"
        "    GROUP BY _b_rule, _b_key\n"
        f"    HAVING COUNT(*) BETWEEN 2 AND {max_block_size}\n"
        "),\n"
        "_mb_members AS (\n"
        "    SELECT b._b_rule, b._b_key, b._uid, v.sz\n"
        "    FROM _mb_blocks AS b\n"
        "    INNER JOIN _mb_valid_blocks AS v ON b._b_rule = v._b_rule AND b._b_key = v._b_key\n"
        "),\n"
        "_mb_pair_weights AS (\n"
        f"    SELECT l._uid AS u, r._uid AS v, {weight_expr}\n"
        "    FROM _mb_members AS l\n"
        "    INNER JOIN _mb_members AS r ON l._b_rule = r._b_rule AND l._b_key = r._b_key AND l._uid < r._uid\n"
        "    GROUP BY l._uid, r._uid\n"
        "),\n"
        "_mb_directed AS (\n"
        "    SELECT u, v, arcs FROM _mb_pair_weights\n"
        "    UNION ALL\n"
        "    SELECT v AS u, u AS v, arcs FROM _mb_pair_weights\n"
        "),\n"
        "_mb_topk AS (\n"
        "    SELECT CASE WHEN u < v THEN u ELSE v END AS unique_id_l, CASE WHEN u < v THEN v ELSE u END AS unique_id_r\n"
        "    FROM _mb_directed\n"
        f"    QUALIFY ROW_NUMBER() OVER (PARTITION BY u ORDER BY arcs DESC, v ASC) <= {k}\n"
        "),\n"
        "_mb_pruned AS (\n"
        f"    {pruned_select}\n"
        ")\n"
        "SELECT unique_id_l, unique_id_r FROM _mb_pruned"
    )
    return "\nUNION\n".join([cte_sql, *exact_selects]) if exact_selects else cte_sql


def prune_candidate_pairs_metablocking(
    con: Any,
    input_table: str,
    block_columns: Sequence[str],
    *,
    unique_id_col: str = "unique_id",
    mode: MetaBlockingMode = "arcs_rcnp",
    k: int = 15,
    max_block_size: int = 400,
    exact_key_rules: Sequence[str] | None = None,
    output_table: str | None = None,
) -> MetaBlockingResult:
    """Execute pre-Splink meta-blocking in DuckDB and materialize pruned pairs to a temp table."""
    _tables(con, input_table)
    sql = build_arcs_metablocking_sql(input_table, block_columns, unique_id_col=unique_id_col, mode=mode, k=k, max_block_size=max_block_size, exact_key_rules=exact_key_rules)
    target = output_table or f"_fuse_mb_{uuid.uuid4().hex[:8]}"
    q_out = su.escape_identifier(target)
    con.execute(f"CREATE OR REPLACE TEMP TABLE {q_out} AS {sql}")
    row = con.execute(f"SELECT COUNT(*) FROM {q_out}").fetchone()
    pair_count = int(row[0]) if row and row[0] is not None else 0
    return MetaBlockingResult(pair_count=pair_count, output_table=target, mode=mode, sql=sql)
