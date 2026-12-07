"""Splink 5 bundled benchmark dataset metadata and declarative configurations (G-16)."""

from __future__ import annotations

from typing import Any

import yaml

from fused_engine.schemas import BenchmarkDatasetInfo

_PRESETS_YAML = """
datasets:
  - {name: fake_1000, description: "Splink 5 synthetic person deduplication dataset (1,000 rows, 251 clusters)", row_count: 1000, cluster_count: 251, mode: dedupe}
  - {name: febrl3, description: "FEBRL3 synthetic demographic deduplication dataset (5,000 rows, 2,000 clusters)", row_count: 5000, cluster_count: 2000, mode: dedupe}
  - {name: febrl3_link_and_dedupe, description: "FEBRL3 two-source link and dedupe dataset (2.5k + 2.5k rows, 2,000 clusters)", row_count: 5000, cluster_count: 2000, mode: link_and_dedupe}
  - {name: febrl4, description: "FEBRL4 two-source record linkage dataset (5k + 5k rows, 5,000 clusters)", row_count: 10000, cluster_count: 5000, mode: link_only}
  - {name: historical_50k, description: "Historical 19th-century UK census deduplication dataset (50,578 rows, 5,156 clusters)", row_count: 50578, cluster_count: 5156, mode: dedupe}
  - {name: transactions_origin_destination, description: "Two-source financial transaction linkage dataset (45k + 45k rows, 45,326 clusters)", row_count: 90652, cluster_count: 45326, mode: link_only}
presets:
  fake_1000:
    link_mode: dedupe
    semantic_types: {first_name: person_name, surname: person_name, dob: date, city: city, email: email}
    macros: [first_name, surname, city, email]
    blocking: [[br_first_name, 'l."first_name" = r."first_name"', Exact match on first_name], [br_surname, 'l."surname" = r."surname"', Exact match on surname], [br_dob, 'l."dob" = r."dob"', Exact match on dob], [br_email, 'l."email" = r."email"', Exact match on email], [br_name_swap_lr, 'l."first_name" = r."surname"', Swapped first_name and surname], [br_email_prefix, 'substr(l."email", 1, 3) = substr(r."email", 1, 3)', Email 3-char prefix match], [br_dob_year, 'substr(CAST(l."dob" AS VARCHAR), 1, 4) = substr(CAST(r."dob" AS VARCHAR), 1, 4)', Exact match on birth year], [br_dob_month_day, 'substr(CAST(l."dob" AS VARCHAR), 6, 5) = substr(CAST(r."dob" AS VARCHAR), 6, 5)', Exact match on birth month and day]]
    training_rules: ['l."first_name" = r."first_name" AND l."dob" = r."dob"', 'l."surname" = r."surname" AND l."city" = r."city"', 'l."email" = r."email"']
    deterministic_matching_rules: ['l."first_name" = r."first_name" AND l."surname" = r."surname" AND l."dob" = r."dob"', 'l."email" = r."email"']
    deterministic_recall: 0.70
    comparisons: [{col: first_name, jw_sentinel: true, levels: [['"first_name_l" = "surname_r" AND "surname_l" = "first_name_r"', Columns reversed], ['jaro_winkler_similarity("first_name_l", "first_name_r") >= 0.92', 'Jaro-Winkler >= 0.92'], ['jaro_winkler_similarity("first_name_l", "first_name_r") >= 0.80', 'Jaro-Winkler >= 0.80']]}, {col: surname, jw: [0.92, 0.80]}, {col: dob, sentinel: 'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) = -100', levels: [['damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) <= 1', 'Damerau-Levenshtein <= 1'], ['damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) <= 2', 'Damerau-Levenshtein <= 2'], ['abs(date_diff(''day'', TRY_CAST("dob_l" AS DATE), TRY_CAST("dob_r" AS DATE))) <= 365', Within 1 year]]}, {col: city, jw: [0.85]}, {col: email, jw: [0.92, 0.80]}]
  febrl3: &febrl
    link_mode: dedupe
    semantic_types: {given_name: person_name, surname: person_name, date_of_birth: date, postcode: postal_code, suburb: city}
    macros: [given_name, surname, street_number, address_1, suburb, state, date_of_birth]
    blocking: [[br_soc_sec_id, 'l."soc_sec_id" = r."soc_sec_id"', Exact match on soc_sec_id], [br_given_surname, 'l."given_name" = r."given_name" AND l."surname" = r."surname"', Exact match on given_name and surname], [br_dob_postcode, 'l."date_of_birth" = r."date_of_birth" AND l."postcode" = r."postcode"', Exact match on date_of_birth and postcode], [br_surname_dob, 'l."surname" = r."surname" AND l."date_of_birth" = r."date_of_birth"', Exact match on surname and date_of_birth], [br_given_dob, 'l."given_name" = r."given_name" AND l."date_of_birth" = r."date_of_birth"', Exact match on given_name and date_of_birth], [br_addr_suburb, 'l."address_1" = r."address_1" AND l."suburb" = r."suburb"', Exact match on address_1 and suburb], [br_postcode_street, 'l."postcode" = r."postcode" AND l."street_number" = r."street_number"', Exact match on postcode and street_number]]
    training_rules: ['l."given_name" = r."given_name" AND l."surname" = r."surname"', 'l."date_of_birth" = r."date_of_birth" AND l."postcode" = r."postcode"', 'l."soc_sec_id" = r."soc_sec_id"']
    deterministic_matching_rules: ['l."soc_sec_id" = r."soc_sec_id" AND l."date_of_birth" = r."date_of_birth"', 'l."given_name" = r."given_name" AND l."surname" = r."surname" AND l."date_of_birth" = r."date_of_birth"']
    deterministic_recall: 0.85
    comparisons: [{col: given_name, jw: [0.92, 0.80]}, {col: surname, jw: [0.92, 0.80]}, {col: date_of_birth, dl: [1, 2]}, {col: soc_sec_id, dl: [1, 2]}, {col: postcode, dl: [1]}, {col: address_1, jw: [0.88]}, {col: suburb, jw: [0.88]}, {col: street_number, tf: false}]
  febrl4: {<<: *febrl, link_mode: link_only}
  febrl3_link_and_dedupe: {<<: *febrl, link_mode: link_and_dedupe}
  transactions_origin_destination:
    link_mode: link_only
    semantic_types: {memo: free_text, transaction_date: date, amount: numeric}
    macros: [memo]
    blocking: [[br_amount_exact, 'l."amount" = r."amount"', Exact match on amount], [br_memo_exact, 'l."memo" = r."memo"', Exact match on memo], [br_memo6_month, 'substr(l."memo", 1, 6) = substr(r."memo", 1, 6) AND date_trunc(''month'', l."transaction_date") = date_trunc(''month'', r."transaction_date")', Memo 6-char prefix and same month], [br_memo4_week, 'substr(l."memo", 1, 4) = substr(r."memo", 1, 4) AND date_trunc(''week'', l."transaction_date") = date_trunc(''week'', r."transaction_date")', Memo 4-char prefix and same week], [br_memo4_plus1d, 'substr(l."memo", 1, 4) = substr(r."memo", 1, 4) AND (r."transaction_date" + INTERVAL 1 DAY) = l."transaction_date"', Memo 4-char prefix and +1 day offset], [br_memo4_plus2d, 'substr(l."memo", 1, 4) = substr(r."memo", 1, 4) AND (r."transaction_date" + INTERVAL 2 DAY) = l."transaction_date"', Memo 4-char prefix and +2 day offset]]
    training_rules: ['l."amount" = r."amount"', 'substr(l."memo", 1, 8) = substr(r."memo", 1, 8) AND date_trunc(''week'', l."transaction_date") = date_trunc(''week'', r."transaction_date")']
    deterministic_matching_rules: ['l."amount" = r."amount" AND substr(l."memo", 1, 6) = substr(r."memo", 1, 6)']
    deterministic_recall: 0.25
    comparisons: [{col: memo, jw_sentinel: true, levels: [['regexp_extract("memo_l", ''^[a-z]+\\s+[a-z]+'', 0) = regexp_extract("memo_r", ''^[a-z]+\\s+[a-z]+'', 0) AND length(regexp_extract("memo_l", ''^[a-z]+\\s+[a-z]+'', 0)) >= 3', Same payer name/initials], ['substr("memo_l", 1, 10) = substr("memo_r", 1, 10)', 10-char prefix match], ['jaro_winkler_similarity("memo_l", "memo_r") >= 0.92', 'Jaro-Winkler >= 0.92'], ['jaro_winkler_similarity("memo_l", "memo_r") >= 0.85', 'Jaro-Winkler >= 0.85'], ['substr("memo_l", 1, 6) = substr("memo_r", 1, 6)', 6-char prefix match], ['jaro_winkler_similarity("memo_l", "memo_r") >= 0.75', 'Jaro-Winkler >= 0.75']]}, {col: transaction_date, custom_levels: [['"transaction_date_l" IS NULL OR "transaction_date_r" IS NULL', 'Null', true], ['"transaction_date_l" = "transaction_date_r"', 'Same day'], ['abs(date_diff(''day'', TRY_CAST("transaction_date_l" AS DATE), TRY_CAST("transaction_date_r" AS DATE))) BETWEEN 1 AND 2', 1 to 2 days after origin], ['abs(date_diff(''day'', TRY_CAST("transaction_date_l" AS DATE), TRY_CAST("transaction_date_r" AS DATE))) BETWEEN 3 AND 5', 3 to 5 days after origin], ['abs(date_diff(''day'', TRY_CAST("transaction_date_l" AS DATE), TRY_CAST("transaction_date_r" AS DATE))) BETWEEN 6 AND 14', 6 to 14 days after origin], [ELSE, All other comparisons]]}, {col: amount, levels: [['abs(CAST("amount_l" AS DOUBLE) - CAST("amount_r" AS DOUBLE)) / GREATEST(ABS(CAST("amount_l" AS DOUBLE)), ABS(CAST("amount_r" AS DOUBLE)), 1.0) <= 0.02', Within 2%], ['abs(CAST("amount_l" AS DOUBLE) - CAST("amount_r" AS DOUBLE)) / GREATEST(ABS(CAST("amount_l" AS DOUBLE)), ABS(CAST("amount_r" AS DOUBLE)), 1.0) <= 0.05', Within 5%], ['abs(CAST("amount_l" AS DOUBLE) - CAST("amount_r" AS DOUBLE)) / GREATEST(ABS(CAST("amount_l" AS DOUBLE)), ABS(CAST("amount_r" AS DOUBLE)), 1.0) <= 0.12', Within 12%]]}]
  historical_50k:
    link_mode: dedupe
    semantic_types: {first_name: person_name, surname: person_name, dob: date, birth_place: city, postcode_fake: postal_code}
    macros: [first_name, surname, birth_place, postcode_fake, occupation, gender]
    blocking: [[br_first_surname, 'l."first_name" = r."first_name" AND l."surname" = r."surname"', Exact match on first_name and surname], [br_outward_pc_year, 'substr(l."postcode_fake", 1, 4) = substr(r."postcode_fake", 1, 4) AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)', Outward postcode and birth year match], [br_birthplace_year, 'l."birth_place" = r."birth_place" AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)', Exact match on birth_place and birth year], [br_surname_year, 'l."surname" = r."surname" AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)', Exact match on surname and birth year], [br_firstname_year, 'l."first_name" = r."first_name" AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)', Exact match on first_name and birth year], [br_postcode_exact, 'l."postcode_fake" = r."postcode_fake"', Exact match on postcode_fake], [br_surname_birthplace, 'l."surname" = r."surname" AND l."birth_place" = r."birth_place"', Exact match on surname and birth_place], [br_firstname_birthplace, 'l."first_name" = r."first_name" AND l."birth_place" = r."birth_place"', Exact match on first_name and birth_place], [br_surname_month_day, 'l."surname" = r."surname" AND substr(l."dob", 6, 5) = substr(r."dob", 6, 5)', Exact match on surname and birth month-day], [br_surname_inward_pc, 'l."surname" = r."surname" AND right(l."postcode_fake", 3) = right(r."postcode_fake", 3)', Exact match on surname and inward postcode], [br_dob_occupation, 'l."dob" = r."dob" AND l."occupation" = r."occupation"', Exact match on dob and occupation], [br_prefix3_year, 'substr(l."first_name", 1, 3) = substr(r."first_name", 1, 3) AND substr(l."surname", 1, 3) = substr(r."surname", 1, 3) AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)', 3-char name prefixes and birth year match], [br_prefix3_birthplace, 'substr(l."first_name", 1, 3) = substr(r."first_name", 1, 3) AND substr(l."surname", 1, 3) = substr(r."surname", 1, 3) AND l."birth_place" = r."birth_place"', 3-char name prefixes and birth_place match]]
    training_rules: ['l."first_name" = r."first_name" AND l."surname" = r."surname" AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)', 'l."postcode_fake" = r."postcode_fake" AND l."birth_place" = r."birth_place"']
    deterministic_matching_rules: ['l."first_name" = r."first_name" AND l."surname" = r."surname" AND l."dob" = r."dob"', 'l."postcode_fake" = r."postcode_fake" AND l."surname" = r."surname"']
    deterministic_recall: 0.50
    comparisons: [{col: first_name, jw: [0.90, 0.80]}, {col: surname, jw: [0.90, 0.80]}, {col: dob, levels: [['damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) <= 1', 'Damerau-Levenshtein <= 1'], ['substr(CAST("dob_l" AS VARCHAR), 1, 4) = substr(CAST("dob_r" AS VARCHAR), 1, 4)', Same birth year], ['substr(CAST("dob_l" AS VARCHAR), 6, 5) = substr(CAST("dob_r" AS VARCHAR), 6, 5)', Same month and day]]}, {col: birth_place, jw: [0.88]}, {col: postcode_fake, levels: [['substr("postcode_fake_l", 1, 4) = substr("postcode_fake_r", 1, 4)', Same outward postcode], ['right("postcode_fake_l", 3) = right("postcode_fake_r", 3)', Same inward postcode]]}, occupation, {col: gender, tf: false}]
"""


def _lvl(sql: str, lbl: str, **kw: Any) -> dict[str, Any]:
    return {"sql_condition": sql, "label": lbl, "label_for_charts": lbl, **kw}


def _clean_text_macro(col: str) -> dict[str, Any]:
    steps = [
        {"type": "trim", "params": {}},
        {"type": "lowercase", "params": {}},
        {"type": "null_if", "params": {"values": [""]}},
    ]
    return {"id": f"macro_{col}", "name": f"Clean {col}", "input_column": col, "output_column": col, "steps": steps}


def _compile_cmp(spec: str | dict[str, Any]) -> dict[str, Any]:
    d: dict[str, Any] = {"col": spec} if isinstance(spec, str) else spec
    col = str(d["col"])
    if "custom_levels" in d:
        lvls = [
            _lvl(r[0], r[1], **({"is_null_level": True} if len(r) > 2 and r[2] else {})) for r in d["custom_levels"]
        ]
        return {"output_column_name": col, "comparison_description": f"Comparison for {col}", "comparison_levels": lvls}
    jw = f'jaro_winkler_similarity("{col}_l", "{col}_r")'
    dl = f'damerau_levenshtein(CAST("{col}_l" AS VARCHAR), CAST("{col}_r" AS VARCHAR))'
    if "jw" in d:
        pairs = [(f"{jw} >= {t:.2f}", f"Jaro-Winkler >= {t:.2f}") for t in d["jw"]]
        sent: str | None = f"{jw} = -100"
    elif "dl" in d:
        pairs = [(f"{dl} <= {k}", f"Damerau-Levenshtein <= {k}") for k in d["dl"]]
        sent = f"{dl} = -100" if len(d["dl"]) > 1 else None
    else:
        pairs = [(str(r[0]), str(r[1])) for r in d.get("levels", [])]
        sent = f"{jw} = -100" if d.get("jw_sentinel") else d.get("sentinel")
    base = f'"{col}_l" IS NULL OR "{col}_r" IS NULL OR TRIM(CAST("{col}_l" AS VARCHAR)) = \'\' OR TRIM(CAST("{col}_r" AS VARCHAR)) = \'\''
    null_c = f"{sent} OR {base}" if sent else base
    lvls = [
        _lvl(null_c, "Null", is_null_level=True),
        _lvl(f'"{col}_l" = "{col}_r"', "Exact match", tf_adjustment=bool(d.get("tf", True))),
        *(_lvl(s, lb) for s, lb in pairs),
        _lvl("ELSE", "All other comparisons"),
    ]
    return {"output_column_name": col, "comparison_description": f"Comparison for {col}", "comparison_levels": lvls}


_RAW: dict[str, Any] = yaml.safe_load(_PRESETS_YAML)
_BUNDLED_DATASETS: list[BenchmarkDatasetInfo] = [
    BenchmarkDatasetInfo(**d, has_ground_truth=True) for d in _RAW["datasets"]
]
_PRESET_CONFIGS: dict[str, dict[str, Any]] = {
    n: {
        "link_mode": r["link_mode"],
        "semantic_types": dict(r["semantic_types"]),
        "macros": [_clean_text_macro(m) for m in r["macros"]],
        "blocking": [{"id": b[0], "rule_sql": b[1], "description": b[2]} for b in r["blocking"]],
        "training_rules": list(r["training_rules"]),
        "deterministic_matching_rules": list(r["deterministic_matching_rules"]),
        "deterministic_recall": float(r["deterministic_recall"]),
        "comparisons": [_compile_cmp(c) for c in r["comparisons"]],
        "truth_col": "cluster",
    }
    for n, r in _RAW["presets"].items()
}
