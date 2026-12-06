"""Blocking rule AST validation (P-11), candidate pair counting, and block skew diagnostics."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

import splink.blocking_analysis as ba
import sqlglot
from splink import DuckDBAPI
from sqlalchemy import delete, text
from sqlalchemy.exc import IntegrityError
from sqlglot import exp as e

from fused_engine import sqlutil as su
from fused_engine.splink_layer._compat import drop_created_tables, drop_sdfs, splink_table_names
from fused_engine.splink_layer.settings import (
    _filter_branch_arrays,
    _infer_explode_arrays,
    _pos_single_afn,
    create_custom_blocking_rule,
)
from fused_engine.splink_layer.slt_scoring import union_proj_exprs, widened_union_cols
from fused_engine.splink_layer.training import (
    SPLINK_BLOCKING_ANALYSIS_LOCK,
    chart_comparisons_from_records,
    compute_splink_n_largest_blocks,
    count_splink_comparisons_from_blocking_rules,
)
from fused_engine.storage.models import Base, BlockingCache

logger = logging.getLogger(__name__)
_DEFAULT_SPLINK_COUNT_FN = count_splink_comparisons_from_blocking_rules
split_top_level_or_rules = su.split_top_level_or_rules
validate_arrays_to_explode = su.validate_arrays_to_explode
_BAD = (e.Drop, e.Create, e.Insert, e.Delete, e.Update, e.Alter, e.Command, e.Select)
_BOTH = {frozenset({"l"}), frozenset({"r"})}
_KEYS = ("rule_sql", "blocking_rule_sql", "blocking_rule", "sql_condition", "rule", "sql", "_engine_sql")
_ID_COL_NAMES = frozenset({"unique_id", "id", "uid", "__row", "rec_id", "record_id", "pk"})
_ID_COL_SUFFIXES = ("_id", "_uid", "_key", "_pk")


class ComparisonCountResult(NamedTuple):
    rule_id: str
    rule_sql: str
    pair_count: int
    cumulative_pair_count: int


class BlockSkewResult(NamedTuple):
    block_key: str
    block_size: int


def is_id_like_column(col_name: str) -> bool:
    low = col_name.lower()
    return low in _ID_COL_NAMES or low.endswith(_ID_COL_SUFFIXES)


def normalize_sql_ast(ast: Any, known: set[str] | None = None, *, dialect: str = "duckdb") -> Any:
    return su.normalize_lr_suffix_ast(ast, known, dialect=dialect)


def _sides(n: Any) -> frozenset[str]:
    return frozenset(t for c in n.find_all(e.Column) if (t := (c.table or "").lower()) in ("l", "r"))


def _is_list_intersect_fn(n: Any) -> bool:
    return isinstance(n, e.Func) and (
        n.name.lower() in ("array_intersect", "list_intersect") or n.sql_name().lower() == "array_intersect"
    )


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
        return (
            e.Column(this=e.to_identifier(c.name, quoted=True), table=e.to_identifier(qual))
            if qual
            else e.column(c.name, quoted=True)
        )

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
    ast = su.normalize_lr_suffix_ast(
        stmts[0], {c.lower() for c in known_columns} if known_columns else None, dialect=dialect
    )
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


def filter_branch_arrays(
    branch_sql: str, arrays_to_explode: list[str] | None, dialect: str = "duckdb"
) -> list[str] | None:
    if (validated := validate_arrays_to_explode(arrays_to_explode)) is None:
        return None
    return [
        str(c)
        for c in _filter_branch_arrays(
            su.normalize_lr_suffix_ast(branch_sql, dialect=dialect), branch_sql, dialect, validated
        )
    ]


def expand_blocking_rule(r: Any) -> list[Any]:
    if not is_rule_enabled(r) or not (sq := extract_rule_sql(r).strip()):
        return []
    arr = _raw_rule_arrays(r)
    kept = [b for b in split_top_level_or_rules(sq) if b]
    multi = len(kept) > 1
    out: list[Any] = []
    for b in kept:
        ast = su.normalize_lr_suffix_ast(b)
        b_arr = _filter_branch_arrays(ast, b, "duckdb", arr) if (multi and arr is not None) else arr
        if b_arr is None or (
            multi and bool(arr) and b_arr == [] and _infer_explode_arrays(ast if ast is not None else b) is None
        ):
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
    ok = [
        r
        for r in rules
        if not (a := su.normalize_lr_suffix_ast(extract_rule_sql(r), avail))
        or {c.name.lower() for c in a.find_all(e.Column) if len(_sides(c)) == 1} <= avail
    ]
    return ok or rules


def _tables(con: Any, tbls: Any) -> list[str]:
    ns = [tbls] if isinstance(tbls, str) else list(tbls.values() if isinstance(tbls, dict) else tbls)
    if not ns:
        raise ValueError("input_tables must not be empty")
    for t in ns:
        try:
            con.execute(f"SELECT 1 FROM {su.escape_identifier(t)} LIMIT 0")  # noqa: S608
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
    src_uids = (
        [s.get("unique_id_col") for s in (cfg_map.get("sources") or ()) if isinstance(s, Mapping)] if cfg_map else []
    )
    top_uids = [cfg_map.get("unique_id_column_name")] if cfg_map else []
    cfg_uids = {u.strip().lower() for u in (*top_uids, *src_uids) if isinstance(u, str) and u.strip()}
    if (
        len({u.lower() for u in t_uids}) == 1
        and (uid_col.lower() in cfg_uids or is_id_like_column(uid_col))
        and all(uid_col.lower() in cs for cs in t_cols)
    ):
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
            ast_node = su.normalize_lr_suffix_ast(d)
            es = str(ast_node.sql("duckdb")) if ast_node else d
            arr = _raw_rule_arrays(b)
            srule: Any = {"blocking_rule": es, "arrays_to_explode": arr} if arr is not None else es
            fp = f"{es}|arr={','.join(arr)}" if arr is not None else es
            norm.append((f"{rid}_{j}" if len(bs) > 1 else rid, d, es, srule, fp))
    return norm


def _parquet_token_for_target(store: Any, target: str) -> str:
    if store is None or getattr(store, "in_memory", True):
        return ""
    cdir = Path(rc) if (rc := getattr(store, "cache_dir", None)) else None
    sdir = Path(rs) if (rs := getattr(store, "sources_dir", None)) else None
    canon = su.canonical_source_name(target)
    cands = [cdir / f"{target}.parquet", cdir / f"norm_{canon}.parquet"] if target.startswith("norm_") and cdir else []
    if sdir:
        cands.extend((sdir / f"{canon}.parquet", sdir / f"{target}.parquet"))
    if cdir and not target.startswith("norm_"):
        cands.append(cdir / f"{target}.parquet")
    for pq_path in cands:
        if pq_path.is_file():
            with contextlib.suppress(OSError):
                st = pq_path.stat()
                return f"pq:{pq_path.name}:{st.st_mtime_ns}:{st.st_size}"
    return ""


def _memory_token_for_target(con: Any, target: str, tot: int) -> str:
    if con is None or not (0 < tot <= 100_000):
        return ""
    with contextlib.suppress(Exception):
        if cols := su.describe_cols(con, target):
            h_expr = f"hash({', '.join(su.escape_identifier(c) for c in cols)})"
            row = con.execute(
                f"SELECT COALESCE(SUM(CAST(({h_expr}) >> 12 AS UBIGINT)), 0), COALESCE(BIT_XOR(CAST({h_expr} AS UBIGINT)), 0) FROM {su.escape_identifier(target)}"  # noqa: S608
            ).fetchone()
            if row is not None:
                return f"mem:{row[0]}:{row[1]}"
    return ""


def blocking_cache_prefix(
    targets: Sequence[str],
    link_type: str,
    prop: float | None,
    seed: int,
    tot: int,
    *,
    con: Any = None,
    store: Any = None,
) -> str:
    eff_prop = prop if (prop is not None and prop < 1.0) else None
    base = f"{','.join(targets)}|{su.normalize_link_mode(link_type)}|{eff_prop}|{seed}|{tot}"
    tokens = [_parquet_token_for_target(store, t) or _memory_token_for_target(con, t, tot) for t in targets]
    if (
        store is not None
        and any(t.startswith("norm_") for t in targets)
        and callable(rc := getattr(store, "read_config", None))
    ):
        with contextlib.suppress(Exception):
            if macros := (rc() or {}).get("macros"):
                tokens.append(
                    f"mac:{hashlib.sha256(json.dumps(macros, sort_keys=True, default=str).encode()).hexdigest()[:12]}"
                )
    active_tokens = [tok for tok in tokens if tok]
    if not active_tokens:
        return base
    ver = hashlib.sha256("|".join(active_tokens).encode()).hexdigest()[:16]
    return f"{base}|v={ver}"


def blocking_rule_cache_key(
    prefix: str, rule_sql: str, arrays_to_explode: Sequence[str] | None = None
) -> tuple[str, str]:
    if arrays_to_explode is not None:
        arr = [str(c) for c in arrays_to_explode if c]
        fp = f"{prefix}|{rule_sql}|arr={','.join(arr)}"
    else:
        fp = f"{prefix}|{rule_sql}"
    return hashlib.sha256(fp.encode()).hexdigest(), fp


def clear_blocking_cache(store: Any) -> int:
    if store is None:
        return 0
    with contextlib.suppress(Exception), store.uow() as u:
        res = u.execute(delete(BlockingCache))
        return int(getattr(res, "rowcount", 0) or 0)
    return 0


def _lookup_blocking_cache(store: Any, hashes: list[str]) -> dict[int, int]:
    if store is None or not hashes:
        return {}
    hit: dict[int, int] = {}
    with contextlib.suppress(Exception), store.uow() as u:
        for i, h in enumerate(hashes):
            if (cached := u.get(BlockingCache, h)) is not None and cached.est_pairs is not None:
                hit[i] = int(cached.est_pairs)
    return hit


def _merge_cache_batch(rows: Sequence[BlockingCache]) -> list[BlockingCache]:
    dedup: dict[str, BlockingCache] = {}
    for r in rows:
        if (prev := dedup.get(r.rule_hash)) is not None:
            dedup[r.rule_hash] = BlockingCache(
                rule_hash=r.rule_hash,
                input_fingerprint=r.input_fingerprint,
                est_pairs=r.est_pairs if r.est_pairs is not None else prev.est_pairs,
                largest_block_json=r.largest_block_json
                if r.largest_block_json is not None
                else prev.largest_block_json,
            )
        else:
            dedup[r.rule_hash] = r
    return list(dedup.values())


def _apply_blocking_cache_rows(u: Any, rows: Sequence[BlockingCache]) -> None:
    for row in rows:
        if (existing := u.get(BlockingCache, row.rule_hash)) is not None:
            existing.input_fingerprint = row.input_fingerprint
            if row.est_pairs is not None:
                existing.est_pairs = row.est_pairs
            if row.largest_block_json is not None:
                existing.largest_block_json = row.largest_block_json
        else:
            u.add(
                BlockingCache(
                    rule_hash=row.rule_hash,
                    input_fingerprint=row.input_fingerprint,
                    est_pairs=row.est_pairs,
                    largest_block_json=row.largest_block_json,
                )
            )
    u.flush()


def upsert_blocking_cache(store: Any, rows: Sequence[BlockingCache]) -> None:
    if not rows or store is None:
        return
    merged = _merge_cache_batch(rows)
    try:
        with store.uow() as u:
            _apply_blocking_cache_rows(u, merged)
    except IntegrityError:
        with contextlib.suppress(Exception), store.uow() as u2:
            u2.execute(text("DROP TABLE IF EXISTS blocking_cache"))
            Base.metadata.create_all(bind=u2.connection())
            _apply_blocking_cache_rows(u2, merged)
    except Exception:
        logger.debug("Skipping blocking_cache upsert due to storage error", exc_info=True)


_persist_blocking_cache = upsert_blocking_cache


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
    return {
        "norm": norm,
        "all_targets": all_targets,
        "targets": targets,
        "tot": tot,
        "max_pairs": max_pairs,
        "non_empty": non_empty,
        "lt": lt,
        "prop": prop,
        "seed": seed,
        "store": store,
    }


def _count_kwargs(ctx: Mapping[str, Any], con: Any, raw_cfg: Any, raw_uid: Any) -> dict[str, Any]:
    cfg_map = _resolve_cfg_map(raw_cfg, ctx["store"])
    uid_col = _resolve_count_uid(con, ctx["targets"], ctx["lt"], raw_uid, cfg_map)
    prop = ctx["prop"]
    eff_prop = 1.0 if (prop is None or ctx["tot"] < 2_000) else float(prop)
    return {"link_type": ctx["lt"], "unique_id_col": uid_col, "cfg": cfg_map, "record_sample_proportion": eff_prop}


def _prepare_sampled_count_tables(
    raw: Any, use_t: list[str], eff_prop: float, seed: int, lt_splink: str, store: Any
) -> tuple[list[str], float, list[str]]:
    if eff_prop >= 1.0:
        return use_t, 1.0, []
    tok = uuid.uuid4().hex[:8]
    sampled, temps, pop_cnts, smp_cnts = list[str](), list[str](), list[int](), list[int]()
    for idx, t in enumerate(use_t):
        t_rows = su.count_table_rows(raw, t, store)
        pop_cnts.append(t_rows)
        ns = max(1, round(eff_prop * t_rows))
        if t_rows > ns:
            tmp = f"_fuse_bcnt_{idx}_{tok}"
            t_seed = su.derive_table_sample_seed(seed, idx)
            raw.execute(
                f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(tmp)} AS {su.project_select_sql(raw, t)} USING SAMPLE reservoir({ns} ROWS) REPEATABLE ({t_seed})"
            )
            temps.append(tmp)
            sampled.append(tmp)
            smp_cnts.append(ns)
        else:
            sampled.append(t)
            smp_cnts.append(t_rows)
    pop_pairs = total_pairs_from_counts(pop_cnts, lt_splink)
    smp_pairs = total_pairs_from_counts(smp_cnts, lt_splink)
    scale = (pop_pairs / smp_pairs) if smp_pairs > 0 else (1.0 / (eff_prop**2))
    return sampled, scale, temps


def _synth_fuse_uid_expr(cols_types: Sequence[tuple[str, str]]) -> str:
    for cname, ctype in cols_types:
        if cname.lower() == "__row" and "INT" in ctype.upper():
            return f"CAST({su.escape_identifier(cname)} AS BIGINT) AS __fuse_uid"
    order_cols = ", ".join(f"{su.escape_identifier(cname)} ASC NULLS LAST" for cname, _ in cols_types)
    return f"row_number() OVER (ORDER BY {order_cols}) AS __fuse_uid" if order_cols else "1::BIGINT AS __fuse_uid"


def _register_shared_count_sdfs(
    raw: Any, api: DuckDBAPI, use_t: list[str], ckw: Mapping[str, Any]
) -> tuple[list[Any], str]:
    tok = uuid.uuid4().hex[:8]
    t_desc = {
        t: [(str(r[0]), str(r[1])) for r in raw.execute(f"DESCRIBE {su.escape_identifier(t)}").fetchall()]
        for t in use_t
    }
    cfg = ckw.get("cfg") if isinstance(ckw.get("cfg"), Mapping) else None
    uid_col = str(
        ckw.get("unique_id_col") or (su.resolve_unique_id_col(raw, use_t[0], cfg) if cfg is not None else "unique_id")
    )
    t_col_sets = [{c.lower() for c, _ in t_desc[t]} for t in use_t]
    synth_uid = uid_col.lower() == "__fuse_uid" or not all(uid_col.lower() in cs for cs in t_col_sets)
    eff_in = "__fuse_uid" if synth_uid else uid_col
    if len(use_t) > 1 or synth_uid:
        base_skip: frozenset[str] = frozenset({"__fuse_uid"}) if synth_uid else frozenset()
        union_cols = widened_union_cols(
            raw, use_t, t_desc, skip_col_low=frozenset({"source_dataset"}) | base_skip
        ) or widened_union_cols(raw, use_t, t_desc, skip_col_low=base_skip or None)
        sdfs: list[Any] = []
        for i, t in enumerate(use_t):
            exprs = union_proj_exprs(union_cols, t_desc[t])
            if synth_uid:
                exprs.insert(0, _synth_fuse_uid_expr(t_desc[t]))
            sdfs.append(
                api.register(
                    raw.sql(f"SELECT {', '.join(exprs)} FROM {su.escape_identifier(t)}"),  # noqa: S608
                    dataset_display_name=t,
                    table_name=f"_fuse_ba_{i}_{tok}",
                )
            )
        return sdfs, ("__fuse_uid" if synth_uid else union_cols[eff_in.lower()][0])
    eff_uid = next((c for c, _ in t_desc[use_t[0]] if c.lower() == eff_in.lower()), eff_in)
    return [
        api.register(raw.table(t), dataset_display_name=t, table_name=f"_fuse_ba_{i}_{tok}")
        for i, t in enumerate(use_t)
    ], eff_uid


def _scale_count_records(
    recs: list[dict[str, Any]], scale: float, eff_prop: float, max_pairs: int
) -> list[dict[str, Any]]:
    if eff_prop >= 1.0:
        return recs
    out: list[dict[str, Any]] = []
    cum = 0
    for r in recs:
        marg = round(int(r.get("marginal_comparison_count") or 0) * scale)
        cum += marg
        out.append(
            {
                **r,
                "marginal_comparison_count": marg,
                "cumulative_comparison_count": cum,
                "total_possible_comparison_count": max_pairs,
                "record_sample_proportion": eff_prop,
                "is_estimate": True,
            }
        )
    return out


def _eval_rules_on_shared_sdfs(
    raw: Any,
    api: DuckDBAPI,
    sdfs: list[Any],
    keep: set[str],
    srules: Sequence[Any],
    lt_splink: Any,
    eff_uid: str,
    scale: float,
    eff_prop: float,
    max_pairs: int,
) -> list[dict[str, Any]]:
    brs = [
        create_custom_blocking_rule(r["blocking_rule"], arrays_to_explode=r.get("arrays_to_explode"))
        if isinstance(r, dict)
        else create_custom_blocking_rule(str(r))
        for r in srules
    ]
    try:
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            raw_recs = cast(
                "list[dict[str, Any]]",
                ba.count_comparisons_from_blocking_rules(
                    sdfs if len(sdfs) > 1 else sdfs[0],
                    blocking_rules=brs,
                    link_type=lt_splink,
                    unique_id_column_name=eff_uid,
                    record_sample_proportion=1.0,
                ),
            )
        return _scale_count_records(raw_recs, scale, eff_prop, max_pairs)
    finally:
        with contextlib.suppress(Exception):
            raw.unregister("result_df")
        su.drop_rel(raw, "result_df")
        drop_created_tables(raw, api, keep=keep)


def _count_with_shared_sdfs(
    con: Any,
    ctx: Mapping[str, Any],
    norm: list[tuple[str, str, str, Any, str]],
    misses: list[int],
    ckw: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    raw: Any = getattr(con, "_raw", con)
    api = DuckDBAPI(connection=raw)
    lt_in = su.normalize_link_mode(ckw.get("link_type"))
    targets: list[str] = list(ctx["targets"])
    multi = lt_in in ("link", "link_only", "link_and_dedupe") and len(targets) >= 2
    lt_splink: Any = ("link_only" if lt_in == "link" else lt_in) if multi else "dedupe_only"
    eff_prop = float(ckw["record_sample_proportion"])
    max_pairs = int(ctx["max_pairs"])
    sampled_t, scale, temp_tbls = _prepare_sampled_count_tables(
        raw, targets if multi else targets[:1], eff_prop, int(ctx["seed"]), lt_splink, ctx["store"]
    )
    sdfs: list[Any] = []
    try:
        sdfs, eff_uid = _register_shared_count_sdfs(raw, api, sampled_t, ckw)
        keep = splink_table_names(api) | {str(getattr(s, "physical_name", "")) for s in sdfs}
        crecs = _eval_rules_on_shared_sdfs(
            raw, api, sdfs, keep, [sr for _, _, _, sr, _ in norm], lt_splink, eff_uid, scale, eff_prop, max_pairs
        )
        miss_recs = {
            i: (
                single[0]
                if (
                    single := _eval_rules_on_shared_sdfs(
                        raw, api, sdfs, keep, [norm[i][3]], lt_splink, eff_uid, scale, eff_prop, max_pairs
                    )
                )
                else {}
            )
            for i in misses
        }
        return crecs, miss_recs
    finally:
        drop_sdfs(*sdfs, force=True)
        drop_created_tables(raw, api)
        for tmp in temp_tbls:
            su.drop_rel(raw, tmp)


def _is_replaced_count_fn(fn: Any) -> bool:
    return fn is not _DEFAULT_SPLINK_COUNT_FN and getattr(fn, "_mock_wraps", None) is None


def _run_count_queries(
    con: Any,
    ctx: Mapping[str, Any],
    norm: list[tuple[str, str, str, Any, str]],
    hs: list[str],
    hit: dict[int, int],
    pfx: str,
    ckw: Mapping[str, Any],
) -> tuple[list[ComparisonCountResult], list[dict[str, Any]]]:
    fn = count_splink_comparisons_from_blocking_rules
    cap = int(ctx["max_pairs"]) if float(ckw["record_sample_proportion"]) < 1.0 else None
    misses = [i for i in range(1, len(norm)) if i not in hit]
    if misses and not _is_replaced_count_fn(fn):
        crecs, miss_recs = _count_with_shared_sdfs(con, ctx, norm, misses, ckw)
    else:
        crecs = fn(con, ctx["targets"], [sr for _, _, _, sr, _ in norm], **ckw)
        miss_recs = {i: (fn(con, ctx["targets"], [norm[i][3]], **ckw) or [{}])[0] for i in misses}
    res: list[ComparisonCountResult] = []
    wr: list[BlockingCache] = []
    for i, (rid, rsql, _esql, _srule, fp) in enumerate(norm):
        rec = crecs[i] if i < len(crecs) else {}
        cum = _clamp_est(max(0, int(rec.get("cumulative_comparison_count") or 0)), cap)
        if i not in hit:
            d0 = rec if i == 0 else miss_recs.get(i, {})
            k = "marginal_comparison_count" if i == 0 else "cumulative_comparison_count"
            hit[i] = _clamp_est(max(0, int(d0.get(k, cum if i == 0 else 0) or 0)), cap)
            wr.append(BlockingCache(rule_hash=hs[i], input_fingerprint=f"{pfx}|{fp}", est_pairs=hit[i]))
        res.append(ComparisonCountResult(rid, rsql, _clamp_est(hit[i], cap), cum))
    upsert_blocking_cache(ctx["store"], wr)
    return res, crecs


def count_or_rule_union(con: Any, input_tables: Any, branches: Sequence[Any], **kw: Any) -> int:
    ctx = _prepare_count_ctx(con, input_tables, branches, kw)
    norm = ctx["norm"]
    if not norm or not ctx["tot"] or (ctx["lt"] in ("link", "link_only") and len(ctx["non_empty"]) < 2):
        return 0
    ckw = _count_kwargs(ctx, con, kw.get("cfg"), kw.get("unique_id_col"))
    cap = int(ctx["max_pairs"]) if float(ckw["record_sample_proportion"]) < 1.0 else None
    pfx = blocking_cache_prefix(
        ctx["all_targets"], ctx["lt"], ctx["prop"], ctx["seed"], ctx["tot"], con=con, store=ctx["store"]
    )
    fp = "||OR||".join(x[4] for x in norm)
    h = hashlib.sha256(f"{pfx}|{fp}".encode()).hexdigest()
    if 0 in (hit := _lookup_blocking_cache(ctx["store"], [h])):
        return _clamp_est(hit[0], cap)
    crecs = count_splink_comparisons_from_blocking_rules(con, ctx["targets"], [sr for _, _, _, sr, _ in norm], **ckw)
    est = _clamp_est(max(0, int((crecs[-1] if crecs else {}).get("cumulative_comparison_count") or 0)), cap)
    upsert_blocking_cache(ctx["store"], [BlockingCache(rule_hash=h, input_fingerprint=f"{pfx}|{fp}", est_pairs=est)])
    return est


def count_comparisons_with_records(
    con: Any, input_tables: Any, rules: Any, **kw: Any
) -> tuple[list[ComparisonCountResult], list[dict[str, Any]] | None, int, float]:
    ctx = _prepare_count_ctx(con, input_tables, rules, kw)
    norm, lt, tot, non_empty = ctx["norm"], ctx["lt"], ctx["tot"], ctx["non_empty"]
    if not norm:
        return [], None, 0, 1.0
    if not tot or (lt in ("link", "link_only") and len(non_empty) < 2):
        return [ComparisonCountResult(i, s, 0, 0) for i, s, _, _, _ in norm], None, 0, 1.0
    pfx = blocking_cache_prefix(ctx["all_targets"], lt, ctx["prop"], ctx["seed"], tot, con=con, store=ctx["store"])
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


def build_blocking_chart_spec_from_counts(
    counts: Sequence[ComparisonCountResult],
    *,
    total_possible_pairs: int,
    record_sample_proportion: float = 1.0,
    raw_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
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


def _tree_skew_where(
    b: Any, explode: set[str] | None, side: str | None, qual: str | None, avail: set[str] | None
) -> str:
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


def _build_skew_where(
    tree: Any, exp_set: set[str], targets: str | list[str], lt: str, t_cols: list[set[str]]
) -> str | list[str]:
    if isinstance(targets, list) and len(targets) >= 3:
        return [_tree_skew_where(tree, exp_set, None, None, tc) for tc in t_cols]
    if isinstance(targets, list) and len(targets) == 2:
        two_link = lt in ("link", "link_only")
        wl = _tree_skew_where(tree, exp_set, "l" if two_link else None, "l", t_cols[0])
        wr = _tree_skew_where(tree, exp_set, "r" if two_link else None, "r", t_cols[1])
        return " AND ".join(w for w in (wl, wr) if w)
    return _tree_skew_where(tree, exp_set, None, None, t_cols[0])


def _run_skew_blocks(
    con: Any, targets: str | list[str], wv: str | list[str], norm_sql: str, n_keys: int, **kw: Any
) -> list[tuple[str, int]]:
    if isinstance(wv, str):
        return compute_splink_n_largest_blocks(con, targets, norm_sql, wv, n_keys, **kw)
    tbl_list = [targets] if isinstance(targets, str) else targets
    raw, tok, views, run_tbls = getattr(con, "_raw", con), uuid.uuid4().hex[:8], list[str](), list[str]()
    try:
        for i, (t, w) in enumerate(zip(tbl_list, wv, strict=True)):
            if w:
                v = f"_fuse_skw_{i}_{tok}"
                raw.execute(
                    f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(v)} AS {su.project_select_sql(raw, t)} WHERE {w}"
                )
                views.append(v)
                run_tbls.append(v)
            else:
                run_tbls.append(t)
        return compute_splink_n_largest_blocks(con, run_tbls, norm_sql, "", n_keys, **kw)
    finally:
        for v in views:
            su.drop_rel(raw, v)


def detect_block_skew(
    con: Any, input_tables: Any, rule: Any, limit: int = 10, link_type: str = "link_and_dedupe"
) -> list[BlockSkewResult]:
    if limit <= 0 or not is_rule_enabled(rule):
        return []
    tbls, lt = _tables(con, input_tables), su.normalize_link_mode(link_type)
    if lt in ("link", "link_only") and len(tbls) < 2:
        return []
    targets: str | list[str] = tbls if (len(tbls) > 1 and lt not in ("dedupe", "dedupe_only")) else tbls[0]
    if not (branches := expand_blocking_rule(rule)):
        raise ValueError(f"Blocking rule '{extract_rule_sql(rule)}' is invalid or lacks an equi-join predicate")
    t_cols = [
        {c.lower() for c in su.describe_cols(con, t)} for t in ([targets] if isinstance(targets, str) else targets)
    ]
    out: list[BlockSkewResult] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for branch in branches:
        bsql = extract_rule_sql(branch)
        if not (tree := su.normalize_lr_suffix_ast(bsql)) or _has_bare_list_intersect(tree):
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
        rows = _run_skew_blocks(
            con, targets, wv, norm_sql, len(keys), n_largest=limit, arrays_to_explode=arr, link_type=lt
        )
        out.extend(BlockSkewResult(k, sz) for k, sz in rows)
    return sorted(out, key=lambda r: (-r.block_size, r.block_key))[:limit]


MetaBlockingMode = Literal["arcs_rcnp", "cbs_cnp"]
MetaBlockingLinkType = Literal["dedupe_only", "link_and_dedupe", "link_only"]


class MetaBlockingResult(NamedTuple):
    pair_count: int
    output_table: str
    mode: MetaBlockingMode
    sql: str


def _validate_metablocking_mode_and_sizes(mode: str, k: object, max_block_size: object) -> MetaBlockingMode:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")
    if isinstance(max_block_size, bool) or not isinstance(max_block_size, int) or max_block_size < 2:
        raise ValueError(f"max_block_size must be an integer >= 2, got {max_block_size!r}")
    if mode == "arcs_rcnp":
        return "arcs_rcnp"
    if mode == "cbs_cnp":
        return "cbs_cnp"
    raise ValueError(f"Unsupported meta-blocking mode {mode!r}; expected 'arcs_rcnp' or 'cbs_cnp'")


def _validate_metablocking_link_type(
    link_type: str, source_dataset_col: str | None
) -> tuple[MetaBlockingLinkType, str | None]:
    q_src = su.escape_identifier(source_dataset_col) if source_dataset_col is not None else None
    if link_type == "dedupe_only":
        return "dedupe_only", q_src
    if link_type == "link_and_dedupe":
        return "link_and_dedupe", q_src
    if link_type == "link_only":
        if q_src is None:
            raise ValueError("source_dataset_col is required when link_type is 'link_only'")
        return "link_only", q_src
    raise ValueError(f"Unsupported link_type {link_type!r}; expected 'dedupe_only', 'link_and_dedupe', or 'link_only'")


def _mb_pair_order_pred(lt: MetaBlockingLinkType, l_alias: str, r_alias: str, src_col: str, uid_col: str) -> str:
    if lt == "link_only":
        return f"{l_alias}.{src_col} < {r_alias}.{src_col}"
    if lt == "dedupe_only":
        return f"{l_alias}.{src_col} = {r_alias}.{src_col} AND {l_alias}.{uid_col} < {r_alias}.{uid_col}"
    return f"({l_alias}.{src_col} < {r_alias}.{src_col} OR ({l_alias}.{src_col} = {r_alias}.{src_col} AND {l_alias}.{uid_col} < {r_alias}.{uid_col}))"


def _build_exact_rule_selects(
    q_tbl: str, q_uid: str, q_src: str | None, lt: MetaBlockingLinkType, exact_key_rules: Sequence[str] | None
) -> list[str]:
    if not exact_key_rules:
        return []
    selects: list[str] = []
    for raw_rule in exact_key_rules:
        for branch in split_top_level_or_rules(raw_rule):
            validated = validate_blocking_sql(branch, dialect="duckdb")
            if q_src is None:
                selects.append(
                    f"SELECT l.{q_uid} AS unique_id_l, r.{q_uid} AS unique_id_r FROM {q_tbl} AS l INNER JOIN {q_tbl} AS r ON ({validated}) AND l.{q_uid} IS NOT NULL AND r.{q_uid} IS NOT NULL AND l.{q_uid} < r.{q_uid}"  # noqa: S608
                )
            else:
                ord_sql = _mb_pair_order_pred(lt, "l", "r", q_src, q_uid)
                selects.append(
                    f"SELECT l.{q_src} AS source_dataset_l, l.{q_uid} AS unique_id_l, r.{q_src} AS source_dataset_r, r.{q_uid} AS unique_id_r "  # noqa: S608
                    f"FROM {q_tbl} AS l INNER JOIN {q_tbl} AS r ON ({validated}) AND l.{q_src} IS NOT NULL AND r.{q_src} IS NOT NULL AND l.{q_uid} IS NOT NULL AND r.{q_uid} IS NOT NULL AND {ord_sql}"
                )
    return selects


def _build_single_source_mb_cte(
    q_tbl: str, q_uid: str, q_cols: Sequence[str], *, valid_mode: MetaBlockingMode, k: int, max_block_size: int
) -> str:
    block_unions = "\n    UNION ALL\n    ".join(
        f"SELECT DISTINCT {idx} AS _b_rule, CAST({q_col} AS VARCHAR) AS _b_key, {q_uid} AS _uid FROM {q_tbl} WHERE {q_uid} IS NOT NULL AND {q_col} IS NOT NULL AND TRIM(CAST({q_col} AS VARCHAR)) <> ''"  # noqa: S608
        for idx, q_col in enumerate(q_cols)
    )
    weight_expr = (
        "SUM(1.0 / (CAST(l.sz AS DOUBLE) * (l.sz - 1) / 2.0)) AS arcs"
        if valid_mode == "arcs_rcnp"
        else "COUNT(*) AS arcs"
    )
    pruned_select = (
        "SELECT unique_id_l, unique_id_r FROM _mb_topk GROUP BY unique_id_l, unique_id_r HAVING COUNT(*) = 2"
        if valid_mode == "arcs_rcnp"
        else "SELECT DISTINCT unique_id_l, unique_id_r FROM _mb_topk"
    )
    return (
        "WITH _mb_blocks AS (\n"  # noqa: S608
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


def _build_multisource_mb_cte(
    q_tbl: str,
    q_uid: str,
    q_src: str,
    q_cols: Sequence[str],
    *,
    valid_mode: MetaBlockingMode,
    valid_lt: MetaBlockingLinkType,
    k: int,
    max_block_size: int,
) -> str:
    block_unions = "\n    UNION ALL\n    ".join(
        f"SELECT DISTINCT {idx} AS _b_rule, CAST({q_col} AS VARCHAR) AS _b_key, {q_src} AS _src, {q_uid} AS _uid FROM {q_tbl} "  # noqa: S608
        f"WHERE {q_src} IS NOT NULL AND {q_uid} IS NOT NULL AND {q_col} IS NOT NULL AND TRIM(CAST({q_col} AS VARCHAR)) <> ''"
        for idx, q_col in enumerate(q_cols)
    )
    grp_cols = "_b_rule, _b_key, _src" if valid_lt == "dedupe_only" else "_b_rule, _b_key"
    join_valid = (
        "b._b_rule = v._b_rule AND b._b_key = v._b_key AND b._src = v._src"
        if valid_lt == "dedupe_only"
        else "b._b_rule = v._b_rule AND b._b_key = v._b_key"
    )
    ord_sql = _mb_pair_order_pred(valid_lt, "l", "r", "_src", "_uid")
    weight_expr = "SUM(1.0 / l.pair_card) AS arcs" if valid_mode == "arcs_rcnp" else "COUNT(*) AS arcs"
    u_lt_v = "u_src < v_src OR (u_src = v_src AND u_uid < v_uid)"
    out_cols = "source_dataset_l, unique_id_l, source_dataset_r, unique_id_r"
    pruned_select = (
        f"SELECT {out_cols} FROM _mb_topk GROUP BY {out_cols} HAVING COUNT(*) = 2"  # noqa: S608
        if valid_mode == "arcs_rcnp"
        else f"SELECT DISTINCT {out_cols} FROM _mb_topk"  # noqa: S608
    )
    if valid_lt == "link_only":
        valid_blocks_cte = (
            "_mb_src_cnts AS (\n"  # noqa: S608
            "    SELECT _b_rule, _b_key, _src, COUNT(*) AS src_sz\n"
            "    FROM _mb_blocks\n"
            "    GROUP BY _b_rule, _b_key, _src\n"
            "),\n"
            "_mb_valid_blocks AS (\n"
            "    SELECT _b_rule, _b_key, SUM(src_sz) AS sz,\n"
            "           (CAST(SUM(src_sz) AS DOUBLE) * CAST(SUM(src_sz) AS DOUBLE) - SUM(CAST(src_sz AS DOUBLE) * CAST(src_sz AS DOUBLE))) / 2.0 AS pair_card\n"
            "    FROM _mb_src_cnts\n"
            "    GROUP BY _b_rule, _b_key\n"
            f"    HAVING SUM(src_sz) BETWEEN 2 AND {max_block_size} AND COUNT(*) >= 2\n"
            "),\n"
        )
    else:
        valid_blocks_cte = (
            "_mb_valid_blocks AS (\n"  # noqa: S608
            f"    SELECT {grp_cols}, COUNT(*) AS sz, CAST(COUNT(*) AS DOUBLE) * (COUNT(*) - 1) / 2.0 AS pair_card\n"
            "    FROM _mb_blocks\n"
            f"    GROUP BY {grp_cols}\n"
            f"    HAVING COUNT(*) BETWEEN 2 AND {max_block_size}\n"
            "),\n"
        )
    return (
        "WITH _mb_blocks AS (\n"  # noqa: S608
        f"    {block_unions}\n"
        "),\n"
        f"{valid_blocks_cte}"
        "_mb_members AS (\n"
        "    SELECT b._b_rule, b._b_key, b._src, b._uid, v.pair_card\n"
        "    FROM _mb_blocks AS b\n"
        f"    INNER JOIN _mb_valid_blocks AS v ON {join_valid}\n"
        "),\n"
        "_mb_pair_weights AS (\n"
        f"    SELECT l._src AS u_src, l._uid AS u_uid, r._src AS v_src, r._uid AS v_uid, {weight_expr}\n"
        "    FROM _mb_members AS l\n"
        f"    INNER JOIN _mb_members AS r ON l._b_rule = r._b_rule AND l._b_key = r._b_key AND {ord_sql}\n"
        "    GROUP BY l._src, l._uid, r._src, r._uid\n"
        "),\n"
        "_mb_directed AS (\n"
        "    SELECT u_src, u_uid, v_src, v_uid, arcs FROM _mb_pair_weights\n"
        "    UNION ALL\n"
        "    SELECT v_src AS u_src, v_uid AS u_uid, u_src AS v_src, u_uid AS v_uid, arcs FROM _mb_pair_weights\n"
        "),\n"
        "_mb_topk AS (\n"
        f"    SELECT CASE WHEN {u_lt_v} THEN u_src ELSE v_src END AS source_dataset_l,\n"
        f"           CASE WHEN {u_lt_v} THEN u_uid ELSE v_uid END AS unique_id_l,\n"
        f"           CASE WHEN {u_lt_v} THEN v_src ELSE u_src END AS source_dataset_r,\n"
        f"           CASE WHEN {u_lt_v} THEN v_uid ELSE u_uid END AS unique_id_r\n"
        "    FROM _mb_directed\n"
        f"    QUALIFY ROW_NUMBER() OVER (PARTITION BY u_src, u_uid ORDER BY arcs DESC, v_src ASC, v_uid ASC) <= {k}\n"
        "),\n"
        "_mb_pruned AS (\n"
        f"    {pruned_select}\n"
        ")\n"
        f"SELECT {out_cols} FROM _mb_pruned"
    )


def build_arcs_metablocking_sql(
    input_table: str,
    block_columns: Sequence[str],
    *,
    unique_id_col: str = "unique_id",
    source_dataset_col: str | None = None,
    link_type: MetaBlockingLinkType = "dedupe_only",
    mode: MetaBlockingMode = "arcs_rcnp",
    k: int = 15,
    max_block_size: int = 400,
    exact_key_rules: Sequence[str] | None = None,
) -> str:
    """Build spillable DuckDB SQL for ARCS RCNP or CBS CNP pre-Splink meta-blocking."""
    valid_mode = _validate_metablocking_mode_and_sizes(mode, k, max_block_size)
    valid_lt, q_src = _validate_metablocking_link_type(link_type, source_dataset_col)
    q_tbl = su.escape_identifier(input_table)
    q_uid = su.escape_identifier(unique_id_col)
    q_cols = list(dict.fromkeys(su.escape_identifier(c) for c in block_columns))
    exact_selects = _build_exact_rule_selects(q_tbl, q_uid, q_src, valid_lt, exact_key_rules)
    if not q_cols and not exact_selects:
        raise ValueError("At least one block_column or exact_key_rule is required")
    if not q_cols:
        return "\nUNION\n".join(exact_selects)
    cte_sql = (
        _build_single_source_mb_cte(q_tbl, q_uid, q_cols, valid_mode=valid_mode, k=k, max_block_size=max_block_size)
        if q_src is None
        else _build_multisource_mb_cte(
            q_tbl, q_uid, q_src, q_cols, valid_mode=valid_mode, valid_lt=valid_lt, k=k, max_block_size=max_block_size
        )
    )
    return "\nUNION\n".join([cte_sql, *exact_selects]) if exact_selects else cte_sql


def prune_candidate_pairs_metablocking(
    con: Any,
    input_table: str,
    block_columns: Sequence[str],
    *,
    unique_id_col: str = "unique_id",
    source_dataset_col: str | None = None,
    link_type: MetaBlockingLinkType = "dedupe_only",
    mode: MetaBlockingMode = "arcs_rcnp",
    k: int = 15,
    max_block_size: int = 400,
    exact_key_rules: Sequence[str] | None = None,
    output_table: str | None = None,
) -> MetaBlockingResult:
    """Execute pre-Splink meta-blocking in DuckDB and materialize pruned pairs to a temp table."""
    _tables(con, input_table)
    sql = build_arcs_metablocking_sql(
        input_table,
        block_columns,
        unique_id_col=unique_id_col,
        source_dataset_col=source_dataset_col,
        link_type=link_type,
        mode=mode,
        k=k,
        max_block_size=max_block_size,
        exact_key_rules=exact_key_rules,
    )
    target = output_table or f"_fuse_mb_{uuid.uuid4().hex[:8]}"
    q_out = su.escape_identifier(target)
    con.execute(f"CREATE OR REPLACE TEMP TABLE {q_out} AS {sql}")
    row = con.execute(f"SELECT COUNT(*) FROM {q_out}").fetchone()  # noqa: S608
    pair_count = int(row[0]) if row and row[0] is not None else 0
    return MetaBlockingResult(pair_count=pair_count, output_table=target, mode=mode, sql=sql)


def _plain_eq_column(ast: Any, avail: Mapping[str, str]) -> str | None:
    node = ast.unnest() if hasattr(ast, "unnest") else ast
    if not isinstance(node, (e.EQ, e.NullSafeEQ)):
        return None
    left, right = node.left, node.right
    if not (isinstance(left, e.Column) and isinstance(right, e.Column)):
        return None
    if {_sides(left), _sides(right)} != _BOTH:
        return None
    low = left.name.lower()
    return avail[low] if low == right.name.lower() and low in avail else None


def split_metablocking_rules(con: Any, input_table: str, rules: Sequence[Any]) -> tuple[list[str], list[str]]:
    """Split enabled rules into plain exact-column block keys and non-exact/compound passthrough rules."""
    avail = {c.lower(): c for c in su.describe_cols(con, input_table) if c}
    if not avail:
        return [], []
    cols: list[str] = []
    seen_cols: set[str] = set()
    passthrough: list[str] = []
    avail_keys = set(avail)
    for r in rules:
        if not is_rule_enabled(r) or not (raw_sql := extract_rule_sql(r).strip()):
            continue
        has_arrays = bool(extract_rule_arrays(r))
        for branch in split_top_level_or_rules(raw_sql):
            ast = su.normalize_lr_suffix_ast(branch, avail_keys)
            col = None if (has_arrays or ast is None) else _plain_eq_column(ast, avail)
            if col is not None:
                if col.lower() not in seen_cols:
                    seen_cols.add(col.lower())
                    cols.append(col)
            elif branch.strip():
                passthrough.append(branch.strip())
    return cols, passthrough


def extract_metablocking_columns(con: Any, input_table: str, rules: Sequence[Any]) -> list[str]:
    """Extract plain exact-equality blocking column names from enabled rules that exist in input_table."""
    return split_metablocking_rules(con, input_table, rules)[0]


def has_array_explode_rules(rules: Sequence[Any]) -> bool:
    """Return True if any enabled blocking rule declares arrays_to_explode."""
    return any(is_rule_enabled(r) and bool(extract_rule_arrays(r)) for r in rules)
