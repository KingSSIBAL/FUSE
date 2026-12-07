"""Spillable DuckDB ARCS RCNP and CBS CNP pre-Splink meta-blocking SQL builders and executors."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from sqlglot import exp as e

from fused_engine import sqlutil as su
from fused_engine.blocking.rules import (
    _BOTH,
    _sides,
    _tables,
    extract_rule_arrays,
    extract_rule_sql,
    is_rule_enabled,
    split_top_level_or_rules,
    validate_blocking_sql,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

MetaBlockingMode = Literal["arcs_rcnp", "cbs_cnp"]
MetaBlockingLinkType = Literal["dedupe_only", "link_and_dedupe", "link_only"]
BlockKeySpec = str | tuple[str, ...]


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


def _normalize_block_key_specs(block_columns: Sequence[BlockKeySpec | Sequence[str]]) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    for item in block_columns:
        parts = (item,) if isinstance(item, str) else tuple(item)
        if (
            spec := tuple(sorted(dict.fromkeys(su.escape_identifier(c) for c in parts if str(c).strip())))
        ) and spec not in out:
            out.append(spec)
    return out


def _block_key_expr_and_filter(spec: tuple[str, ...]) -> tuple[str, str]:
    if len(spec) == 1:
        c = spec[0]
        return f"CAST({c} AS VARCHAR)", f"{c} IS NOT NULL AND TRIM(CAST({c} AS VARCHAR)) <> ''"
    parts = ", '|', ".join(f"LENGTH(CAST({c} AS VARCHAR)), ':', CAST({c} AS VARCHAR)" for c in spec)
    filt = " AND ".join(f"{c} IS NOT NULL AND TRIM(CAST({c} AS VARCHAR)) <> ''" for c in spec)
    return f"CONCAT({parts})", filt


def _block_union_sql(q_tbl: str, q_specs: Sequence[tuple[str, ...]], extra_cols: str, extra_notnull: str) -> str:
    clauses = []
    for idx, spec in enumerate(q_specs):
        key_expr, key_notnull = _block_key_expr_and_filter(spec)
        clauses.append(
            f"SELECT DISTINCT {idx} AS _b_rule, {key_expr} AS _b_key, {extra_cols} FROM {q_tbl} "  # noqa: S608
            f"WHERE {extra_notnull} AND {key_notnull}"
        )
    return "\n    UNION ALL\n    ".join(clauses)


def _build_single_source_mb_cte(
    q_tbl: str,
    q_uid: str,
    q_specs: Sequence[tuple[str, ...]],
    *,
    valid_mode: MetaBlockingMode,
    k: int,
    max_block_size: int,
) -> str:
    block_unions = _block_union_sql(q_tbl, q_specs, f"{q_uid} AS _uid", f"{q_uid} IS NOT NULL")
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
    q_specs: Sequence[tuple[str, ...]],
    *,
    valid_mode: MetaBlockingMode,
    valid_lt: MetaBlockingLinkType,
    k: int,
    max_block_size: int,
) -> str:
    block_unions = _block_union_sql(
        q_tbl, q_specs, f"{q_src} AS _src, {q_uid} AS _uid", f"{q_src} IS NOT NULL AND {q_uid} IS NOT NULL"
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
    block_columns: Sequence[BlockKeySpec | Sequence[str]],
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
    q_specs = _normalize_block_key_specs(block_columns)
    exact_selects = _build_exact_rule_selects(q_tbl, q_uid, q_src, valid_lt, exact_key_rules)
    if not q_specs and not exact_selects:
        raise ValueError("At least one block_column or exact_key_rule is required")
    if not q_specs:
        return "\nUNION\n".join(exact_selects)
    cte_sql = (
        _build_single_source_mb_cte(q_tbl, q_uid, q_specs, valid_mode=valid_mode, k=k, max_block_size=max_block_size)
        if q_src is None
        else _build_multisource_mb_cte(
            q_tbl, q_uid, q_src, q_specs, valid_mode=valid_mode, valid_lt=valid_lt, k=k, max_block_size=max_block_size
        )
    )
    return "\nUNION\n".join([cte_sql, *exact_selects]) if exact_selects else cte_sql


def prune_candidate_pairs_metablocking(
    con: Any,
    input_table: str,
    block_columns: Sequence[BlockKeySpec | Sequence[str]],
    *,
    unique_id_col: str = "unique_id",
    source_dataset_col: str | None = None,
    link_type: MetaBlockingLinkType = "dedupe_only",
    mode: MetaBlockingMode = "arcs_rcnp",
    k: int = 15,
    max_block_size: int = 400,
    exact_key_rules: Sequence[str] | None = None,
    output_table: str | None = None,
    output_parquet: Path | str | None = None,
) -> MetaBlockingResult:
    """Execute pre-Splink meta-blocking in DuckDB and materialize pruned pairs to a temp table or parquet."""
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
    if output_parquet is not None:
        import pyarrow.parquet as pq

        pq_path = Path(output_parquet).resolve()
        su.copy_parquet_atomic(con, sql, pq_path)
        pair_count = int(pq.read_metadata(pq_path).num_rows) if pq_path.is_file() else 0
        return MetaBlockingResult(pair_count=pair_count, output_table=str(pq_path), mode=mode, sql=sql)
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


def _conjunctive_eq_columns(ast: Any, avail: Mapping[str, str]) -> list[str] | None:
    stack: list[Any] = [ast]
    cols: list[str] = []
    seen: set[str] = set()
    while stack:
        cur = stack.pop()
        cur = cur.unnest() if hasattr(cur, "unnest") else cur
        if isinstance(cur, e.And):
            stack.extend((cur.right, cur.left))
            continue
        if (col := _plain_eq_column(cur, avail)) is None:
            return None
        if col.lower() not in seen:
            seen.add(col.lower())
            cols.append(col)
    return cols or None


def _collect_rule_keys(
    con: Any, input_table: str, rules: Sequence[Any], *, allow_compound: bool
) -> tuple[list[BlockKeySpec], list[str]]:
    avail = {c.lower(): c for c in su.describe_cols(con, input_table) if c}
    if not avail:
        return [], []
    keys: list[BlockKeySpec] = []
    seen: set[BlockKeySpec] = set()
    passthrough: list[str] = []
    avail_keys = set(avail)
    for r in rules:
        if not is_rule_enabled(r) or not (raw_sql := extract_rule_sql(r).strip()):
            continue
        has_arrays = bool(extract_rule_arrays(r))
        for branch in split_top_level_or_rules(raw_sql):
            ast = None if has_arrays else su.normalize_lr_suffix_ast(branch, avail_keys)
            matched = (
                None
                if ast is None
                else (
                    _conjunctive_eq_columns(ast, avail)
                    if allow_compound
                    else ([c] if (c := _plain_eq_column(ast, avail)) else None)
                )
            )
            if matched is not None:
                spec: BlockKeySpec = matched[0] if len(matched) == 1 else tuple(sorted(matched, key=str.lower))
                norm = spec.lower() if isinstance(spec, str) else tuple(c.lower() for c in spec)
                if norm not in seen:
                    seen.add(norm)
                    keys.append(spec)
            elif branch.strip():
                passthrough.append(branch.strip())
    return keys, passthrough


def split_metablocking_rules(con: Any, input_table: str, rules: Sequence[Any]) -> tuple[list[str], list[str]]:
    """Split enabled rules into plain exact-column block keys and non-exact/compound passthrough rules."""
    keys, passthrough = _collect_rule_keys(con, input_table, rules, allow_compound=False)
    return [k for k in keys if isinstance(k, str)], passthrough


def split_metablocking_rule_keys(
    con: Any, input_table: str, rules: Sequence[Any]
) -> tuple[list[BlockKeySpec], list[str]]:
    """Split enabled rules into single/composite exact-column block keys (for ARCS/CBS pruning) and passthrough SQL."""
    return _collect_rule_keys(con, input_table, rules, allow_compound=True)


def has_array_explode_rules(rules: Sequence[Any]) -> bool:
    """Return True if any enabled blocking rule declares arrays_to_explode."""
    return any(is_rule_enabled(r) and bool(extract_rule_arrays(r)) for r in rules)
