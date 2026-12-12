"""S2_br deterministic 128-bit binary-quantized org SimHash signature and branch-number conflict gate."""

from __future__ import annotations

import hashlib
import math
import unicodedata
import uuid
from collections.abc import Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine.schemas import (
    ComparisonConfig,
    ComparisonLevel,
    MacroDefinition,
    MacroPreviewResponse,
    MacroPreviewRow,
)
from fused_engine.sqlutil import SAFE_IDENTIFIER_REGEX, escape_identifier, open_ephemeral_duckdb, sql_str

if TYPE_CHECKING:
    from collections.abc import Sequence

ORG_SIMHASH_STEP = "org_simhash_128"
ORG_SIMHASH_ALIASES: tuple[str, ...] = ("simhash_128", "s2_br")
ORG_SIMHASH_SUFFIX = "_s2br"
DEFAULT_ORG_SIMHASH_SEED = 42
DEFAULT_ORG_HAMMING_THRESHOLDS: tuple[int, ...] = (16, 28, 38)

_ORG_SIMHASH_NAMES: frozenset[str] = frozenset({ORG_SIMHASH_STEP, *ORG_SIMHASH_ALIASES})
_SCALE_52 = float(1 << 52)
_TWO_PI = 2.0 * math.pi
_GENERIC_TOKEN_WEIGHT: float = 0.25
_ORG_GENERIC_TOKENS: frozenset[str] = frozenset(
    {
        "ag",
        "and",
        "as",
        "associates",
        "bv",
        "co",
        "company",
        "corp",
        "corporation",
        "enterprise",
        "enterprises",
        "global",
        "gmbh",
        "group",
        "holding",
        "holdings",
        "inc",
        "incorporated",
        "industries",
        "international",
        "intl",
        "kk",
        "limited",
        "llc",
        "llp",
        "lp",
        "ltd",
        "nv",
        "of",
        "oy",
        "partners",
        "plc",
        "pty",
        "sa",
        "sarl",
        "services",
        "solutions",
        "spa",
        "systems",
        "technologies",
        "the",
    }
)
_GENERIC_TOKENS_SQL = ", ".join(sql_str(tok) for tok in sorted(_ORG_GENERIC_TOKENS))

# Matches explicit branch/unit/store designators followed by a numeric id while avoiding
# bare street numbers, years, or ordinals (e.g., "123 MAIN ST", "2024 HOLDINGS", "1ST AVE").
# Uses zero-width \b so regexp_extract_all captures multiple branch tokens ("BRANCH 1 UNIT 2").
_BRANCH_NUMBER_REGEX = (
    r"(?:(?:^|[^a-z0-9])#[\s\-]*"
    r"|\b(?:(?:branch|store|unit|site|plant|depot|outlet|br\.)(?:[\s.\-/#]*(?:no\.?[\s.\-/#]*)?)"
    r"|br(?:[\s\-/#]+(?:no\.?[\s.\-/#]*)?)"
    r"|no\.[\s\-]*))"
    r"([0-9]+)\b"
)

_DEFAULT_3_TIER_PRIORS: tuple[tuple[float, float], ...] = (
    (0.55, 0.001),  # exact match
    (0.25, 0.005),  # Hamming <= 16
    (0.12, 0.02),  # Hamming <= 28
    (0.05, 0.03),  # Hamming <= 38
    (0.005, 0.05),  # branch conflict
    (0.025, 0.894),  # ELSE
)


def _norm_step(step_type: str) -> str:
    low = step_type.strip().lower()
    return ORG_SIMHASH_STEP if low in _ORG_SIMHASH_NAMES else low


def _validate_col_name(col: str, label: str = "column") -> str:
    clean = col.strip()
    if not clean or not SAFE_IDENTIFIER_REGEX.fullmatch(clean):
        raise ValueError(f"Invalid {label} identifier: {col!r}")
    return clean


def validate_org_simhash_params(params: Mapping[str, Any] | None = None) -> int:
    """Validate org_simhash_128 parameters and return the integer projection seed."""
    if params is None:
        return DEFAULT_ORG_SIMHASH_SEED
    if not isinstance(params, Mapping):
        raise TypeError("org_simhash_128 params must be a mapping")
    raw_seed = params.get("seed", DEFAULT_ORG_SIMHASH_SEED)
    if raw_seed is None:
        return DEFAULT_ORG_SIMHASH_SEED
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        raise ValueError(f"org_simhash_128 seed must be an integer, got {raw_seed!r}")
    if raw_seed < 0 or raw_seed > (1 << 63) - 1:
        raise ValueError(f"org_simhash_128 seed out of range [0, 2^63 - 1]: {raw_seed}")
    return raw_seed


def is_org_simhash_macro(macro: MacroDefinition) -> bool:
    """Return True iff the macro contains an enabled org_simhash_128 step (or alias)."""
    return any(_norm_step(s.type) == ORG_SIMHASH_STEP for s in (macro.steps or ()) if getattr(s, "enabled", True))


def validate_org_simhash_macro(macro: MacroDefinition) -> int:
    """Validate macro placement/output rules for org_simhash_128 and return its seed."""
    enabled = [s for s in (macro.steps or ()) if getattr(s, "enabled", True)]
    seen_sig = False
    seed = DEFAULT_ORG_SIMHASH_SEED
    for st in enabled:
        if seen_sig:
            raise ValueError(f"Cannot chain step '{st.type}' after signature-producing step '{ORG_SIMHASH_STEP}'")
        if _norm_step(st.type) == ORG_SIMHASH_STEP:
            seed = validate_org_simhash_params(st.params)
            seen_sig = True
    if seen_sig and macro.output_column.strip().lower() == macro.input_column.strip().lower():
        raise ValueError(
            f"Signature step '{ORG_SIMHASH_STEP}' cannot overwrite column '{macro.input_column}' in-place; "
            f"use a derived output_column (e.g. '{macro.input_column}{ORG_SIMHASH_SUFFIX}')."
        )
    return seed


def _normalize_org_text(text: str) -> str:
    """Fold accents and case matching DuckDB `lower(strip_accents(x))` with Unicode L/N token boundaries."""
    stripped = "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")
    folded = unicodedata.normalize("NFC", stripped).lower()
    out: list[str] = []
    in_tok = False
    for ch in folded:
        if unicodedata.category(ch)[0] in ("L", "N"):
            out.append(ch)
            in_tok = True
        elif in_tok:
            out.append(" ")
            in_tok = False
    return "".join(out).strip()


def extract_org_feature_weights(text: str) -> dict[str, float]:
    """Extract deterministic length-normalized and suffix-downweighted word + 3-gram feature weights."""
    norm = _normalize_org_text(text)
    if not norm:
        return {}
    weights: dict[str, float] = {}
    for word in dict.fromkeys(w for w in norm.split(" ") if w):
        bw = _GENERIC_TOKEN_WEIGHT if word in _ORG_GENERIC_TOKENS else 1.0
        if len(word) < 3:
            bw *= 0.5
        wkey = f"w:{word}"
        weights[wkey] = weights.get(wkey, 0.0) + bw
        if len(word) >= 3:
            gw = bw / math.sqrt(len(word) - 2)
            for gram in dict.fromkeys(word[i : i + 3] for i in range(len(word) - 2)):
                gkey = f"g:{gram}"
                weights[gkey] = weights.get(gkey, 0.0) + gw
    return weights


def extract_org_features(text: str) -> tuple[str, ...]:
    """Extract deterministic, word-order-invariant unique word tokens and per-word character 3-grams."""
    return tuple(sorted(extract_org_feature_weights(text)))


def _box_muller_quad(seed: int, qidx: int, feat: str) -> tuple[float, float, float, float]:
    digest = hashlib.sha256(f"{seed}:{qidx}:{feat}".encode()).hexdigest()
    u0 = (int(digest[0:13], 16) + 0.5) / _SCALE_52
    u1 = (int(digest[13:26], 16) + 0.5) / _SCALE_52
    u2 = (int(digest[26:39], 16) + 0.5) / _SCALE_52
    u3 = (int(digest[39:52], 16) + 0.5) / _SCALE_52
    r0 = math.sqrt(-2.0 * math.log(u0))
    t0 = _TWO_PI * u1
    r1 = math.sqrt(-2.0 * math.log(u2))
    t1 = _TWO_PI * u3
    return (r0 * math.cos(t0), r0 * math.sin(t0), r1 * math.cos(t1), r1 * math.sin(t1))


def _normalize_feature_items(features: Mapping[str, float] | Sequence[str]) -> list[tuple[str, float]]:
    if isinstance(features, Mapping):
        out: list[tuple[str, float]] = []
        for k, v in features.items():
            if isinstance(v, bool):
                raise ValueError(f"Feature weight for {k!r} must be a finite number, got bool")
            fw = float(v)
            if not math.isfinite(fw):
                raise ValueError(f"Feature weight for {k!r} must be finite, got {v!r}")
            if fw != 0.0:
                out.append((str(k), fw))
        if not out:
            return []
        # Rescale by max |w| so SimHash remains strictly scale-invariant even near 1e308 (PR43-97).
        max_abs = max(abs(w) for _, w in out)
        return [(k, w / max_abs) for k, w in out]
    return [(str(f), 1.0) for f in dict.fromkeys(features)]


def _quad_bitmask(items: Sequence[tuple[str, float]], seed: int, qidx: int) -> int:
    s0 = s1 = s2 = s3 = 0.0
    for feat, weight in items:
        g0, g1, g2, g3 = _box_muller_quad(seed, qidx, feat)
        s0 += weight * g0
        s1 += weight * g1
        s2 += weight * g2
        s3 += weight * g3
    return (1 if s0 >= 0.0 else 0) | (2 if s1 >= 0.0 else 0) | (4 if s2 >= 0.0 else 0) | (8 if s3 >= 0.0 else 0)


def simhash_128_from_features(
    features: Mapping[str, float] | Sequence[str], *, seed: int = DEFAULT_ORG_SIMHASH_SEED
) -> tuple[int, int]:
    """Compute deterministic 128-bit Charikar Gaussian-hyperplane SimHash as `(lo, hi)` uint64 pair."""
    valid_seed = validate_org_simhash_params({"seed": seed})
    items = _normalize_feature_items(features)
    if not items:
        return (0, 0)
    lo = 0
    hi = 0
    for qidx in range(32):
        nibble = _quad_bitmask(items, valid_seed, qidx)
        if qidx < 16:
            lo |= nibble << (qidx * 4)
        else:
            hi |= nibble << ((qidx - 16) * 4)
    return (lo, hi)


def simhash_128_from_text(text: str | None, *, seed: int = DEFAULT_ORG_SIMHASH_SEED) -> tuple[int, int] | None:
    """Compute deterministic 128-bit S2_br SimHash `(lo, hi)` for a raw organization name string."""
    if text is None:
        return None
    feats = extract_org_feature_weights(text)
    if not feats:
        return None
    return simhash_128_from_features(feats, seed=seed)


def simhash_128_hamming(sig_a: tuple[int, int], sig_b: tuple[int, int]) -> int:
    """Compute Hamming distance in `[0, 128]` between two `(lo, hi)` 128-bit signatures."""
    return (sig_a[0] ^ sig_b[0]).bit_count() + (sig_a[1] ^ sig_b[1]).bit_count()


def simhash_128_pyarrow_array(values: Sequence[str | None], *, seed: int = DEFAULT_ORG_SIMHASH_SEED) -> pa.Array:
    """Convert raw org strings into a PyArrow `struct<lo: uint64, hi: uint64>` array."""
    valid_seed = validate_org_simhash_params({"seed": seed})
    struct_type = pa.struct([("lo", pa.uint64()), ("hi", pa.uint64())])
    cache: dict[str, dict[str, int] | None] = {}
    out: list[dict[str, int] | None] = []
    for val in values:
        if val is None:
            out.append(None)
            continue
        key = str(val)
        if key not in cache:
            feats = extract_org_feature_weights(key)
            if not feats:
                cache[key] = None
            else:
                lo, hi = simhash_128_from_features(feats, seed=valid_seed)
                cache[key] = {"lo": lo, "hi": hi}
        out.append(cache[key])
    return pa.array(out, type=struct_type)


def compile_org_simhash_sql(
    distinct_source_sql: str,
    *,
    seed: int = DEFAULT_ORG_SIMHASH_SEED,
    raw_col: str = "__raw_val",
    out_col: str = "__norm_val",
) -> str:
    """Build pure spillable DuckDB SQL computing `STRUCT(lo UBIGINT, hi UBIGINT)` per distinct input value.

    Produces bit-for-bit identical `(lo, hi)` pairs to `simhash_128_from_text` using SHA-256 + Box-Muller
    Gaussian projections and zero non-spillable array/list aggregation functions.
    """
    valid_seed = validate_org_simhash_params({"seed": seed})
    rv = escape_identifier(raw_col)
    ov = escape_identifier(out_col)
    # Isolate internal raw key alias so raw_col='__lo' / '__hi' never collides with CTE columns (PR43-97).
    ik_name = "__s2br_in"
    while ik_name.lower() in {raw_col.lower(), out_col.lower()}:
        ik_name += "_"
    ik = escape_identifier(ik_name)
    seed_lit = sql_str(f"{valid_seed}:")
    return (
        f'WITH "__src_vals" AS (\n'  # noqa: S608
        f'    SELECT {rv} AS {ik} FROM (\n    {distinct_source_sql}\n    ) AS "__s2br_sub"\n'
        f"),\n"
        f'"__norm" AS (\n'
        f"    SELECT {ik},\n"
        f"           trim(regexp_replace(lower(strip_accents(CAST({ik} AS VARCHAR))), '[^\\p{{L}}\\p{{N}}]+', ' ', 'g')) AS \"__s2br_s\"\n"
        f'    FROM "__src_vals"\n'
        f"    WHERE {ik} IS NOT NULL\n"
        f"),\n"
        f'"__words" AS (\n'
        f'    SELECT DISTINCT {ik}, "__s2br_w",\n'
        f'           (CASE WHEN "__s2br_w" IN ({_GENERIC_TOKENS_SQL}) THEN {_GENERIC_TOKEN_WEIGHT} ELSE 1.0 END)\n'
        f'           * (CASE WHEN length("__s2br_w") < 3 THEN 0.5 ELSE 1.0 END) AS "__s2br_bw"\n'
        f'    FROM (SELECT {ik}, unnest(str_split("__s2br_s", \' \')) AS "__s2br_w" FROM "__norm" WHERE length("__s2br_s") > 0) AS "__ws"\n'
        f'    WHERE length("__s2br_w") > 0\n'
        f"),\n"
        f'"__word_grams" AS (\n'
        f'    SELECT DISTINCT {ik}, "__s2br_w", \'g:\' || substr("__s2br_w", "__pos", 3) AS "__s2br_feat",\n'
        f'           "__s2br_bw" / sqrt(CAST(length("__s2br_w") - 2 AS DOUBLE)) AS "__s2br_fw"\n'
        f'    FROM "__words", generate_series(1, GREATEST(0, length("__s2br_w") - 2)) AS "__t"("__pos")\n'
        f'    WHERE length("__s2br_w") >= 3\n'
        f"),\n"
        f'"__feats" AS (\n'
        f'    SELECT {ik}, "__s2br_feat", SUM("__s2br_fw") AS "__s2br_fw"\n'
        f"    FROM (\n"
        f'        SELECT {ik}, \'w:\' || "__s2br_w" AS "__s2br_feat", "__s2br_bw" AS "__s2br_fw" FROM "__words"\n'
        f"        UNION ALL\n"
        f'        SELECT {ik}, "__s2br_feat", "__s2br_fw" FROM "__word_grams"\n'
        f'    ) AS "__all_f"\n'
        f'    GROUP BY {ik}, "__s2br_feat"\n'
        f"),\n"
        f'"__uniq_feats" AS (\n'
        f'    SELECT DISTINCT "__s2br_feat" FROM "__feats"\n'
        f"),\n"
        f'"__feat_hashes" AS (\n'
        f'    SELECT uf."__s2br_feat", q."__qidx",\n'
        f'           sha256({seed_lit} || CAST(q."__qidx" AS VARCHAR) || \':\' || uf."__s2br_feat") AS "__h"\n'
        f'    FROM "__uniq_feats" AS uf\n'
        f'    CROSS JOIN generate_series(0, 31) AS q("__qidx")\n'
        f"),\n"
        f'"__feat_gauss" AS (\n'
        f'    SELECT "__s2br_feat", "__qidx",\n'
        f'           sqrt(-2.0 * ln((CAST(CAST(\'0x\' || substr("__h", 1, 13) AS UBIGINT) AS DOUBLE) + 0.5) / 4503599627370496.0)) AS "__r0",\n'
        f'           2.0 * pi() * ((CAST(CAST(\'0x\' || substr("__h", 14, 13) AS UBIGINT) AS DOUBLE) + 0.5) / 4503599627370496.0) AS "__t0",\n'
        f'           sqrt(-2.0 * ln((CAST(CAST(\'0x\' || substr("__h", 27, 13) AS UBIGINT) AS DOUBLE) + 0.5) / 4503599627370496.0)) AS "__r1",\n'
        f'           2.0 * pi() * ((CAST(CAST(\'0x\' || substr("__h", 40, 13) AS UBIGINT) AS DOUBLE) + 0.5) / 4503599627370496.0) AS "__t1"\n'
        f'    FROM "__feat_hashes"\n'
        f"),\n"
        f'"__feat_proj" AS (\n'
        f'    SELECT "__s2br_feat", "__qidx",\n'
        f'           "__r0" * cos("__t0") AS "__g0", "__r0" * sin("__t0") AS "__g1",\n'
        f'           "__r1" * cos("__t1") AS "__g2", "__r1" * sin("__t1") AS "__g3"\n'
        f'    FROM "__feat_gauss"\n'
        f"),\n"
        f'"__acc" AS (\n'
        f'    SELECT f.{ik}, fp."__qidx",\n'
        f'           SUM(f."__s2br_fw" * fp."__g0") AS "__s0", SUM(f."__s2br_fw" * fp."__g1") AS "__s1",\n'
        f'           SUM(f."__s2br_fw" * fp."__g2") AS "__s2", SUM(f."__s2br_fw" * fp."__g3") AS "__s3"\n'
        f'    FROM "__feats" AS f\n'
        f'    JOIN "__feat_proj" AS fp ON fp."__s2br_feat" = f."__s2br_feat"\n'
        f'    GROUP BY f.{ik}, fp."__qidx"\n'
        f"),\n"
        f'"__packed" AS (\n'
        f"    SELECT {ik},\n"
        f"           CAST(COALESCE(bit_or(\n"
        f'               CASE WHEN "__qidx" < 16 THEN\n'
        f'                   (CASE WHEN "__s0" >= 0.0 THEN (CAST(1 AS UBIGINT) << CAST("__qidx" * 4 AS UBIGINT)) ELSE CAST(0 AS UBIGINT) END)\n'
        f'                   | (CASE WHEN "__s1" >= 0.0 THEN (CAST(1 AS UBIGINT) << CAST("__qidx" * 4 + 1 AS UBIGINT)) ELSE CAST(0 AS UBIGINT) END)\n'
        f'                   | (CASE WHEN "__s2" >= 0.0 THEN (CAST(1 AS UBIGINT) << CAST("__qidx" * 4 + 2 AS UBIGINT)) ELSE CAST(0 AS UBIGINT) END)\n'
        f'                   | (CASE WHEN "__s3" >= 0.0 THEN (CAST(1 AS UBIGINT) << CAST("__qidx" * 4 + 3 AS UBIGINT)) ELSE CAST(0 AS UBIGINT) END)\n'
        f"               ELSE CAST(0 AS UBIGINT) END\n"
        f'           ), CAST(0 AS UBIGINT)) AS UBIGINT) AS "__s2br_lo",\n'
        f"           CAST(COALESCE(bit_or(\n"
        f'               CASE WHEN "__qidx" >= 16 THEN\n'
        f'                   (CASE WHEN "__s0" >= 0.0 THEN (CAST(1 AS UBIGINT) << CAST(("__qidx" - 16) * 4 AS UBIGINT)) ELSE CAST(0 AS UBIGINT) END)\n'
        f'                   | (CASE WHEN "__s1" >= 0.0 THEN (CAST(1 AS UBIGINT) << CAST(("__qidx" - 16) * 4 + 1 AS UBIGINT)) ELSE CAST(0 AS UBIGINT) END)\n'
        f'                   | (CASE WHEN "__s2" >= 0.0 THEN (CAST(1 AS UBIGINT) << CAST(("__qidx" - 16) * 4 + 2 AS UBIGINT)) ELSE CAST(0 AS UBIGINT) END)\n'
        f'                   | (CASE WHEN "__s3" >= 0.0 THEN (CAST(1 AS UBIGINT) << CAST(("__qidx" - 16) * 4 + 3 AS UBIGINT)) ELSE CAST(0 AS UBIGINT) END)\n'
        f"               ELSE CAST(0 AS UBIGINT) END\n"
        f'           ), CAST(0 AS UBIGINT)) AS UBIGINT) AS "__s2br_hi"\n'
        f'    FROM "__acc"\n'
        f"    GROUP BY {ik}\n"
        f")\n"
        f"SELECT v.{ik} AS {rv},\n"
        f'       CASE WHEN v.{ik} IS NULL OR p."__s2br_lo" IS NULL THEN CAST(NULL AS STRUCT(lo UBIGINT, hi UBIGINT))\n'
        f"       ELSE {{'lo': CAST(p.\"__s2br_lo\" AS UBIGINT), 'hi': CAST(p.\"__s2br_hi\" AS UBIGINT)}}\n"
        f"       END AS {ov}\n"
        f'FROM "__src_vals" AS v\n'
        f'LEFT JOIN "__packed" AS p ON p.{ik} = v.{ik}'
    )


def plan_org_simhash_sql(
    cur: Any | None,
    idx: int,
    macro: MacroDefinition,
    input_expr: str,
    distinct_source_sql: str,
    ddls: list[str],
    jns: list[str],
    drops: list[str],
    d_by: dict[str, tuple[str, str]],
) -> str:
    """Plan or materialize a distinct-value `org_simhash_128` lookup table and return the joined column expr."""
    seed = validate_org_simhash_macro(macro)
    rv = escape_identifier("__raw_val")
    nv = escape_identifier("__norm_val")
    tag = hashlib.sha256(macro.id.encode()).hexdigest()[:8]
    dt = escape_identifier(f"__dict_s2br_{idx}_{tag}")
    select_sql = compile_org_simhash_sql(distinct_source_sql, seed=seed)
    ddl = f"CREATE OR REPLACE TEMP TABLE {dt} AS\n{select_sql};"
    drops.append(f"DROP TABLE IF EXISTS {dt};")
    if cur is not None:
        cur.execute(ddl)
    else:
        ddls.append(ddl)
    jns.append(f"LEFT JOIN {dt} ON ({input_expr}) IS NOT DISTINCT FROM {dt}.{rv}")
    d_by[macro.output_column.lower()] = (dt, nv)
    return f"{dt}.{nv}"


def _format_sig_preview(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, Mapping):
        lo = int(val["lo"])
        hi = int(val["hi"])
        return f"s2br:{hi:016x}{lo:016x}"
    return str(val)


def preview_org_simhash(
    con: Any | None, sample_values: Sequence[str | None], params: Mapping[str, Any] | None = None
) -> MacroPreviewResponse:
    """Preview `org_simhash_128` output on sample organization names using DuckDB SQL."""
    if not sample_values:
        return MacroPreviewResponse(input_values=[], output_values=[], rows=[])
    seed = validate_org_simhash_params(params)
    owned = con is None
    cur: Any = open_ephemeral_duckdb() if owned else con
    reg = f"__fuse_s2br_prev_{uuid.uuid4().hex[:10]}"
    try:
        uniq = list(dict.fromkeys(sample_values))
        raw_tbl = pa.table({"__raw_val": pa.array([None if v is None else str(v) for v in uniq], type=pa.string())})
        cur.register(reg, raw_tbl)
        src_sql = f'SELECT DISTINCT "__raw_val" FROM {escape_identifier(reg)}'  # noqa: S608
        rows_out = cur.execute(compile_org_simhash_sql(src_sql, seed=seed)).fetchall()
        mp = {rv: _format_sig_preview(sv) for rv, sv in rows_out}
        outs: list[str | None] = []
        preview_rows: list[MacroPreviewRow] = []
        for iv in sample_values:
            si = None if iv is None else str(iv)
            so = mp.get(si)
            outs.append(so)
            preview_rows.append(MacroPreviewRow(input_value=si, output_value=so))
        return MacroPreviewResponse(input_values=list(sample_values), output_values=outs, rows=preview_rows)
    finally:
        if cur is not None:
            with suppress(Exception):
                cur.unregister(reg)
            if owned:
                cur.close()


def simhash_hamming_sql(sig_col: str) -> str:
    """Return Splink/DuckDB SQL computing Hamming distance `[0, 128]` on a `STRUCT(lo UBIGINT, hi UBIGINT)` pair."""
    col = _validate_col_name(sig_col, "signature column")
    sig_l = escape_identifier(f"{col}_l")
    sig_r = escape_identifier(f"{col}_r")
    return (
        f"bit_count(xor(struct_extract({sig_l}, 'lo'), struct_extract({sig_r}, 'lo')))"
        f" + bit_count(xor(struct_extract({sig_l}, 'hi'), struct_extract({sig_r}, 'hi')))"
    )


def simhash_agreement_sql(sig_col: str) -> str:
    """Return Splink/DuckDB SQL computing 1-bit SimHash agreement fraction `(128 - hamming) / 128`."""
    return f"(128.0 - ({simhash_hamming_sql(sig_col)})) / 128.0"


def branch_number_extract_sql(col_expr: str) -> str:
    """Return pure DuckDB SQL extracting all normalized (leading-zero-stripped) branch/unit numbers, or `''`."""
    pat_lit = sql_str(_BRANCH_NUMBER_REGEX)
    extracted = f"array_to_string(regexp_extract_all(lower(CAST({col_expr} AS VARCHAR)), {pat_lit}, 1), ',')"
    return f"regexp_replace({extracted}, '(^|,)0+([0-9]+)', '\\1\\2', 'g')"


def branch_conflict_predicate_sql(col: str) -> str:
    """Return Splink/DuckDB predicate that is TRUE iff both sides have a non-empty branch number and they differ."""
    clean = _validate_col_name(col, "name column")
    bl = branch_number_extract_sql(escape_identifier(f"{clean}_l"))
    br = branch_number_extract_sql(escape_identifier(f"{clean}_r"))
    return f"({bl} != '' AND {br} != '' AND {bl} != {br})"


def _validate_hamming_thresholds(thresholds: Sequence[object]) -> tuple[int, ...]:
    if not thresholds:
        raise ValueError("hamming_thresholds must contain at least one integer in [1, 127]")
    out: list[int] = []
    for t in thresholds:
        if isinstance(t, bool) or not isinstance(t, int) or not (1 <= t <= 127):
            raise ValueError(f"Invalid Hamming threshold: {t!r}; expected int in [1, 127]")
        out.append(t)
    return tuple(sorted(set(out)))


def build_org_simhash_branch_comparison(
    name_col: str, sig_col: str | None = None, *, hamming_thresholds: Sequence[int] = DEFAULT_ORG_HAMMING_THRESHOLDS
) -> ComparisonConfig:
    """Build an opt-in Splink 5 ComparisonConfig for multi-token org names using S2_br + branch conflict gate."""
    col = _validate_col_name(name_col, "name column")
    sig = _validate_col_name(sig_col if sig_col is not None else f"{col}{ORG_SIMHASH_SUFFIX}", "signature column")
    tiers = _validate_hamming_thresholds(hamming_thresholds)
    use_priors = len(tiers) == 3

    name_l, name_r = escape_identifier(f"{col}_l"), escape_identifier(f"{col}_r")
    sig_l, sig_r = escape_identifier(f"{sig}_l"), escape_identifier(f"{sig}_r")
    ham_expr = simhash_hamming_sql(sig)
    conflict_sql = branch_conflict_predicate_sql(col)

    null_sql = (
        f"{name_l} IS NULL OR {name_r} IS NULL "
        f"OR TRIM(CAST({name_l} AS VARCHAR)) = '' OR TRIM(CAST({name_r} AS VARCHAR)) = '' "
        f"OR {sig_l} IS NULL OR {sig_r} IS NULL"
    )
    # Order levels monotonically from Exact (highest gamma) -> Hamming tiers (guarded by NOT conflict) -> Branch conflict -> ELSE (PR43-30).
    levels: list[ComparisonLevel] = [
        ComparisonLevel(sql_condition=null_sql, label="Null", label_for_charts="Null", is_null_level=True),
        ComparisonLevel(
            sql_condition=f"{name_l} = {name_r}",
            label=f"Exact match on {col}",
            label_for_charts=f"Exact match on {col}",
            tf_adjustment=True,
            tf_adjustment_column=col,
            m_probability=_DEFAULT_3_TIER_PRIORS[0][0] if use_priors else None,
            u_probability=_DEFAULT_3_TIER_PRIORS[0][1] if use_priors else None,
        ),
    ]
    for idx, threshold in enumerate(tiers):
        prior = _DEFAULT_3_TIER_PRIORS[idx + 1] if use_priors else (None, None)
        levels.append(
            ComparisonLevel(
                sql_condition=f"NOT {conflict_sql} AND ({ham_expr} <= {threshold})",
                label=f"S2_br Hamming <= {threshold}",
                label_for_charts=f"S2_br Hamming <= {threshold}",
                m_probability=prior[0],
                u_probability=prior[1],
            )
        )
    levels.extend(
        (
            ComparisonLevel(
                sql_condition=conflict_sql,
                label="Branch number conflict",
                label_for_charts="Branch number conflict",
                m_probability=_DEFAULT_3_TIER_PRIORS[4][0] if use_priors else None,
                u_probability=_DEFAULT_3_TIER_PRIORS[4][1] if use_priors else None,
            ),
            ComparisonLevel(
                sql_condition="ELSE",
                label="All other comparisons",
                label_for_charts="All other comparisons",
                m_probability=_DEFAULT_3_TIER_PRIORS[5][0] if use_priors else None,
                u_probability=_DEFAULT_3_TIER_PRIORS[5][1] if use_priors else None,
            ),
        )
    )
    return ComparisonConfig(
        output_column_name=col,
        comparison_description=(
            "Opt-in S2_br 128-bit SimHash + branch-number conflict gate "
            "(multi-token org/company names only; do not use for person names or short prefix memos)"
        ),
        comparison_levels=levels,
    )
