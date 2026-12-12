"""Spillable DuckDB B1 rare-token IDF array blocking macro (`rare_token_idf`)."""

from __future__ import annotations

import uuid
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine.normalize.compiler import is_array_step, normalize_step_type, validate_step
from fused_engine.sqlutil import canonical_link_type, escape_identifier

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fused_engine.schemas import MacroDefinition, MacroStep

RARE_TOKEN_IDF_STEP: str = "rare_token_idf"  # noqa: S105
RARE_TOKEN_IDF_ALIASES: frozenset[str] = frozenset({"idf_rare_tokens", "b1_idf"})
_ALL_RARE_TOKEN_NAMES: frozenset[str] = frozenset({RARE_TOKEN_IDF_STEP, *RARE_TOKEN_IDF_ALIASES})
_WORD_REGEX: str = r"[\p{L}\p{N}]{2,}"
_DEFAULT_MIN_DF: int = 2
_DEFAULT_MAX_DF: int = 200
_DEFAULT_TOP_K: int = 2
_MAX_TOP_K: int = 2


def is_rare_token_idf_step(step_type: str) -> bool:
    """Return True when ``step_type`` names the B1 rare-token IDF step or one of its aliases."""
    return step_type.strip().lower() in _ALL_RARE_TOKEN_NAMES


def is_rare_token_idf_macro(macro: MacroDefinition) -> bool:
    """Return True when any enabled step in ``macro`` is ``rare_token_idf`` (or an alias)."""
    return any(is_rare_token_idf_step(st.type) for st in (macro.steps or ()) if getattr(st, "enabled", True))


def _parse_int_param(params: Mapping[str, Any], key: str, default: int) -> int:
    raw = params.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"rare_token_idf parameter '{key}' must be an integer, got {raw!r}")
    return raw


def validate_rare_token_idf_params(params: Mapping[str, Any] | None = None) -> tuple[int, int, int]:
    """Validate and normalize ``(min_df, max_df, top_k)`` parameters for ``rare_token_idf``."""
    if params is None:
        return _DEFAULT_MIN_DF, _DEFAULT_MAX_DF, _DEFAULT_TOP_K
    if not isinstance(params, dict):
        raise TypeError("rare_token_idf params must be a dict")
    min_df = _parse_int_param(params, "min_df", _DEFAULT_MIN_DF)
    max_df = _parse_int_param(params, "max_df", _DEFAULT_MAX_DF)
    top_k = _parse_int_param(params, "top_k", _DEFAULT_TOP_K)
    if min_df < 1:
        raise ValueError(f"rare_token_idf 'min_df' must be >= 1, got {min_df}")
    if max_df < min_df:
        raise ValueError(f"rare_token_idf 'max_df' ({max_df}) must be >= 'min_df' ({min_df})")
    if not 1 <= top_k <= _MAX_TOP_K:
        raise ValueError(f"rare_token_idf 'top_k' must be between 1 and {_MAX_TOP_K}, got {top_k}")
    return min_df, max_df, top_k


def validate_rare_token_idf_macro(macro: MacroDefinition) -> tuple[list[MacroStep], MacroStep]:
    """Validate a macro containing ``rare_token_idf`` and return ``(pre_steps, rt_step)``.

    Rejects in-place overwrites (``output_column == input_column``) and any enabled step
    chained after the array-producing ``rare_token_idf`` step.
    """
    pre_steps: list[MacroStep] = []
    rt_step: MacroStep | None = None
    for st in (s for s in (macro.steps or ()) if getattr(s, "enabled", True)):
        if rt_step is not None:
            raise ValueError(f"Cannot chain step '{st.type}' after array-producing step '{rt_step.type}'")
        if is_rare_token_idf_step(st.type):
            validate_rare_token_idf_params(st.params)
            rt_step = st
            continue
        nt = normalize_step_type(st.type)
        validate_step(nt, st.params)
        if is_array_step(nt, st.params):
            raise ValueError(f"Cannot chain step '{RARE_TOKEN_IDF_STEP}' after array-producing step '{st.type}'")
        pre_steps.append(st)
    if rt_step is None:
        raise ValueError(f"Macro '{macro.id}' does not contain an enabled '{RARE_TOKEN_IDF_STEP}' step")
    if macro.output_column.strip().lower() == macro.input_column.strip().lower():
        raise ValueError(
            f"Array-producing step '{rt_step.type}' cannot overwrite column '{macro.input_column}' in-place; "
            f"use a derived output_column (e.g. '{macro.input_column}_rare_tokens')."
        )
    return pre_steps, rt_step


def _fixed_top_k_array_sql(top_k: int) -> str:
    t1 = "MAX(CASE WHEN rn = 1 THEN tok END)"
    if top_k == 1:
        return f"CASE WHEN {t1} IS NOT NULL THEN [{t1}] ELSE CAST([] AS VARCHAR[]) END"
    t2 = "MAX(CASE WHEN rn = 2 THEN tok END)"
    return (
        f"CASE WHEN {t2} IS NOT NULL THEN [{t1}, {t2}] WHEN {t1} IS NOT NULL THEN [{t1}] ELSE CAST([] AS VARCHAR[]) END"
    )


def plan_rare_token_idf_sql(
    temp_table: str,
    source_from_sql: str,
    row_id_expr: str,
    input_expr: str,
    params: Mapping[str, Any] | None = None,
    *,
    df_corpus_from_sql: str | None = None,
    link_type: str | None = None,
) -> tuple[str, str, str, str]:
    """Compile spillable DuckDB SQL for B1 rare-token IDF extraction.

    Returns ``(ddl_sql, join_sql, value_expr_sql, drop_sql)`` using pure hash aggregation,
    window ranking, fixed-length literal array construction, and hash-join back on ``__row_id``
    (zero non-spillable ``list()``/``array_agg()``/``string_agg()``/``list_sort()`` calls).
    When ``df_corpus_from_sql`` is provided (e.g. a ``UNION ALL`` returning ``"__txt"`` across
    linked source tables), document frequency ``__tok_df`` is computed over that corpus so
    1:1 multi-source pairs retain shared tokens with ``df_corpus = 2``.
    """
    if not temp_table.strip():
        raise ValueError("temp_table must be a non-empty identifier")
    min_df, max_df, top_k = validate_rare_token_idf_params(params)
    rt_ident = escape_identifier(temp_table)
    arr_expr = _fixed_top_k_array_sql(top_k)
    if df_corpus_from_sql is not None and df_corpus_from_sql.strip():
        df_ctes = (
            f"__corpus_rows AS (\n"  # noqa: S608
            f'    SELECT row_number() OVER () AS "__doc_id", CAST("__txt" AS VARCHAR) AS "__txt"\n'
            f"    FROM (\n{df_corpus_from_sql}\n    ) AS __corpus_src\n"
            f'    WHERE "__txt" IS NOT NULL\n'
            f"),\n"
            f"__corpus_toks AS (\n"
            f'    SELECT DISTINCT "__doc_id", tok\n'
            f"    FROM (\n"
            f'        SELECT "__doc_id", UNNEST(regexp_extract_all(LOWER("__txt"), \'{_WORD_REGEX}\')) AS tok\n'
            f"        FROM __corpus_rows\n"
            f"    ) AS __corpus_exploded\n"
            f"),\n"
            f"__tok_df AS (\n"
            f"    SELECT tok, COUNT(*) AS df\n"
            f"    FROM __corpus_toks\n"
            f"    GROUP BY tok\n"
            f"    HAVING COUNT(*) BETWEEN {min_df} AND {max_df}\n"
            f"),\n"
        )
    else:
        # Without pooled corpus DF in link_only mode, 1:1 cross-source tokens have local df=1 (PR43-60).
        eff_min_df = 1 if (link_type is not None and canonical_link_type(link_type) == "link_only") else min_df
        df_ctes = (
            f"__tok_df AS (\n"  # noqa: S608
            f"    SELECT tok, COUNT(*) AS df\n"
            f"    FROM __row_toks\n"
            f"    GROUP BY tok\n"
            f"    HAVING COUNT(*) BETWEEN {eff_min_df} AND {max_df}\n"
            f"),\n"
        )
    ddl_sql = (
        f"CREATE OR REPLACE TEMP TABLE {rt_ident} AS\n"  # noqa: S608
        f"WITH __src_rows AS (\n"
        f'    SELECT {row_id_expr} AS "__row_id", CAST({input_expr} AS VARCHAR) AS "__txt"\n'
        f"    FROM {source_from_sql}\n"
        f"    WHERE ({input_expr}) IS NOT NULL\n"
        f"),\n"
        f"__row_toks AS (\n"
        f'    SELECT DISTINCT "__row_id", tok\n'
        f"    FROM (\n"
        f'        SELECT "__row_id", UNNEST(regexp_extract_all(LOWER("__txt"), \'{_WORD_REGEX}\')) AS tok\n'
        f"        FROM __src_rows\n"
        f"    ) AS __exploded\n"
        f"),\n"
        f"{df_ctes}"
        f"__ranked AS (\n"
        f"    SELECT\n"
        f'        r."__row_id",\n'
        f"        r.tok,\n"
        f'        ROW_NUMBER() OVER (PARTITION BY r."__row_id" ORDER BY d.df ASC, r.tok ASC) AS rn\n'
        f"    FROM __row_toks AS r\n"
        f"    INNER JOIN __tok_df AS d ON r.tok = d.tok\n"
        f")\n"
        f"SELECT\n"
        f'    "__row_id",\n'
        f'    {arr_expr} AS "__rare_tokens"\n'
        f"FROM __ranked\n"
        f"WHERE rn <= {top_k}\n"
        f'GROUP BY "__row_id";'
    )
    join_sql = f'LEFT JOIN {rt_ident} ON {row_id_expr} = {rt_ident}."__row_id"'
    value_expr_sql = (
        f"CASE WHEN ({input_expr}) IS NULL THEN CAST(NULL AS VARCHAR[]) "
        f'ELSE COALESCE({rt_ident}."__rare_tokens", CAST([] AS VARCHAR[])) END'
    )
    drop_sql = f"DROP TABLE IF EXISTS {rt_ident};"
    return ddl_sql, join_sql, value_expr_sql, drop_sql


def preview_rare_token_idf(
    con: Any,
    sample_values: Sequence[str | None],
    params: Mapping[str, Any] | None = None,
    *,
    link_type: str | None = None,
) -> list[list[str] | None]:
    """Evaluate B1 rare-token IDF over ``sample_values`` in DuckDB preserving row order and counts."""
    validate_rare_token_idf_params(params)
    if not sample_values:
        return []
    suffix = uuid.uuid4().hex[:10]
    in_name = f"__rt_prev_in_{suffix}"
    rt_name = f"__rt_prev_out_{suffix}"
    in_ident = escape_identifier(in_name)
    tbl = pa.table(
        {
            "__row": pa.array(range(len(sample_values)), type=pa.int64()),
            "__val": pa.array([None if v is None else str(v) for v in sample_values], type=pa.string()),
        }
    )
    ddl_sql, join_sql, val_expr, drop_sql = plan_rare_token_idf_sql(
        rt_name, f'{in_ident} AS "src"', '"src"."__row"', '"src"."__val"', params, link_type=link_type
    )
    con.register(in_name, tbl)
    try:
        con.execute(ddl_sql)
        rows = con.execute(
            f'SELECT {val_expr} AS "__out" FROM {in_ident} AS "src"\n{join_sql}\nORDER BY "src"."__row"'  # noqa: S608
        ).fetchall()
        return [None if r[0] is None else list(r[0]) for r in rows]
    finally:
        with suppress(Exception):
            con.execute(drop_sql)
        with suppress(Exception):
            con.unregister(in_name)
