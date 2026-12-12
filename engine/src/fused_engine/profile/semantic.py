"""Semantic column type auto-suggestion heuristics and normalization recommendations."""

from __future__ import annotations

import contextlib
import re
from typing import Any

from pydantic import Field

from fused_engine import sqlutil as su
from fused_engine.profile.cache import _BOOL_TYPES, _TIME_TYPES, _scalar_base_type, is_numeric_type, is_temporal_type
from fused_engine.schemas import FuseBaseModel

_I = re.IGNORECASE
COMPILED_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+$"),
    # Require 7-15 total digits so 5-digit US ZIP codes never tie phone (PR43-99).
    "phone": re.compile(
        r"^(?=(?:\D*\d){7,15}\D*$)\+?[0-9]{1,4}?[-.\s]?\(?[0-9]{1,4}?\)?[-.\s]?[0-9]{1,4}[-.\s]?[0-9]{1,4}[-.\s]?[0-9]{1,9}$"
    ),
    "person_name": re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ'\u2019\-\.\s]{2,50}$"),
    "date_iso": re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"),
    "date_us": re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}$"),
    "date_eu": re.compile(r"^\d{1,2}[-.]\d{1,2}[-.]\d{2,4}$"),
    "numeric_id": re.compile(r"^[0-9]+$"),
    "url": re.compile(r"^(?:https?:\/\/)?(?:www\.)?[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+(?:\/[^\s]*)?$", _I),
    "ip_address": re.compile(
        r"^(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$"
    ),
    "postal_code": re.compile(r"^(?:\d{5}(?:-\d{4})?|[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}|[A-Z]\d[A-Z] ?\d[A-Z]\d)$", _I),
    "uuid": re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$"),
    "address_suffix": re.compile(
        r"\b(?:Street|St\.?|Road|Rd\.?|Avenue|Ave\.?|Boulevard|Blvd\.?|Lane|Ln\.?|Drive|Dr\.?|Way|Court|Ct\.?|Highway|Hwy\.?)\b",
        _I,
    ),
    "company_suffix": re.compile(r"\b(?:Inc\.?|LLC|Ltd\.?|GmbH|Corp\.?|Corporation|Company|Co\.?|SA|BV|AG)\b", _I),
}
_NH_SPEC = (
    ("email", "email e_mail mail email_address emailaddress", "email e_mail mail_addr"),
    (
        "phone",
        "phone tel mobile cell fax telephone phone_number phonenumber",
        "phone telephone mobile phone_no phone_num cell_phone",
    ),
    (
        "person_name",
        "name full_name first_name last_name fname lname surname given_name forename fullname firstname lastname",
        "name first_name last_name surname given_name full_name",
    ),
    (
        "date",
        "date dob birth_date birthdate created_at updated_at timestamp registered_at",
        "date time dob created updated timestamp",
    ),
    ("url", "url website link homepage web_address", "url website web_addr link href"),
    ("ip_address", "ip ip_address client_ip remote_ip ipv4 ipv6", "ip_addr client_ip remote_ip"),
    ("postal_code", "zip zipcode postal postal_code postcode pincode zip_code", "zip postal postcode"),
    ("numeric_id", "id pk key identifier ssn code", "_id id_ identifier"),
    ("uuid", "uuid guid", "uuid guid"),
    ("boolean", "active enabled is_active has_account flag status_flag", "is_ has_ flag_ can_ should_"),
    (
        "categorical",
        "category type status tier gender role country state priority",
        "category type status tier gender role",
    ),
    ("address", "address street addr line1 line2 street_address", "address street addr"),
    (
        "free_text",
        "notes comment comments description details remarks summary text message body bio",
        "notes comment description details remarks summary text body bio",
    ),
    (
        "company_name",
        "company company_name org organization firm employer vendor agency",
        "company org_ _org organization firm vendor",
    ),
)
NAME_HEURISTICS: dict[str, dict[str, list[str]]] = {
    k: {"exact": ex.split(), "contains": ct.split()} for k, ex, ct in _NH_SPEC
}
_NEG_NAMES: dict[str, tuple[str, ...]] = {
    "person_name": (
        "file_name",
        "filename",
        "table_name",
        "column_name",
        "database_name",
        "event_name",
        "product_name",
        "company_name",
        "org_name",
        "domain_name",
        "tag_name",
        "type_name",
        "status_name",
        "item_name",
        "project_name",
    ),
    "email": ("email_verified", "is_email", "has_email"),
    "phone": ("phone_verified", "has_phone", "is_phone"),
}
_NORM_RAW = "email:trim lower|phone:trim phone_e164|person_name:trim strip_accents title double_metaphone|date:trim date_iso|datetime:trim date_iso|url:trim lower|ip_address:trim lower|postal_code:trim upper|numeric_id:trim|uuid:trim lower|boolean:trim lower|categorical:trim upper|free_text:trim collapse_spaces|address:trim title collapse_spaces|company_name:trim strip_accents upper|numeric:trim|unknown:"
_NORMS: dict[str, list[str]] = {k: v.split() for part in _NORM_RAW.split("|") for k, v in [part.split(":", 1)]}
# Prefer more specific structured semantic types on equal-confidence ties (PR43-99).
_SEMANTIC_TIE_PRIORITY: dict[str, int] = {
    "uuid": 0,
    "email": 1,
    "ip_address": 2,
    "url": 3,
    "postal_code": 4,
    "date": 5,
    "phone": 6,
    "boolean": 7,
    "person_name": 8,
    "company_name": 9,
    "address": 10,
    "numeric_id": 11,
    "numeric": 12,
    "categorical": 13,
    "free_text": 14,
}


class SemanticSuggestion(FuseBaseModel):
    column: str
    suggested_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    recommended_normalizations: list[str] = Field(default_factory=list)
    matched_rules: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)


def get_recommended_normalizations(semantic_type: str) -> list[str]:
    return list(_NORMS.get(semantic_type, []))


def evaluate_column_name_heuristics(column_name: str) -> dict[str, float]:
    c, scores = column_name.lower().strip(), dict[str, float]()
    for sem, pat in NAME_HEURISTICS.items():
        if any(neg in c for neg in _NEG_NAMES.get(sem, ())):
            scores[sem] = 0.0
        elif c in pat["exact"] or any(sub in c for sub in pat["contains"]):
            scores[sem] = 1.0 if c in pat["exact"] else 0.75
    return scores


def _score_text_patterns(
    vs: list[str], dtype: str, total_count: int, distinct_count: int, avg_length: float | None
) -> dict[str, float]:
    n, p = len(vs), COMPILED_PATTERNS
    sc: dict[str, float] = {
        k: sum(1 for v in vs if p[k].match(v)) / n
        for k in ("email", "phone", "url", "ip_address", "postal_code", "uuid")
    }
    sc["date"] = sum(1 for v in vs if p["date_iso"].match(v) or p["date_us"].match(v) or p["date_eu"].match(v)) / n
    bool_set = {"true", "false", "0", "1", "yes", "no", "t", "f", "y", "n"}
    sc["boolean"] = (sum(1 for v in vs if v.lower() in bool_set) / n) if distinct_count <= 2 else 0.0
    sc["address"] = sum(1 for v in vs if p["address_suffix"].search(v)) / n
    sc["company_name"] = sum(1 for v in vs if p["company_suffix"].search(v)) / n
    digit_ratio = sum(1 for v in vs if any(ch.isdigit() for ch in v)) / n
    if sc["email"] < 0.2 and sc["url"] < 0.2 and digit_ratio < 0.2:
        mw = sum(1 for v in vs if len(v.split()) >= 2) / n
        sc["person_name"] = (sum(1 for v in vs if p["person_name"].match(v)) / n) * (0.95 if mw >= 0.5 else 0.4)
    if (nid := sum(1 for v in vs if p["numeric_id"].match(v)) / n) >= 0.8:
        dr = distinct_count / max(total_count, 1) if total_count > 0 else 1.0
        sc["numeric_id"] = nid * (0.8 if dr > 0.5 else 0.5)
    if is_numeric_type(dtype):
        sc["numeric"] = 0.75 if sc.get("numeric_id", 0.0) >= 0.8 else 0.85
    return sc


def _score_values(
    values: list[Any], dtype: str, total_count: int, distinct_count: int, avg_length: float | None
) -> dict[str, float]:
    if not (vs := [str(v).strip() for v in values if v is not None and str(v).strip() != ""]):
        return {}
    base = _scalar_base_type(dtype)
    if is_temporal_type(dtype) or base in _TIME_TYPES:
        return {"date": 0.95}
    if base in _BOOL_TYPES:
        return {"boolean": 0.95}
    sc = _score_text_patterns(vs, dtype, total_count, distinct_count, avg_length)
    n = len(vs)
    if (
        distinct_count > 0 and (distinct_count <= 25 or (total_count > 50 and distinct_count / total_count < 0.15))
    ) or (len(set(vs)) <= 5 and n >= 3):
        sc["categorical"] = 0.75
    if (avg_length if avg_length is not None else sum(len(v) for v in vs) / n) > 35 and sum(
        1 for v in vs if " " in v
    ) / n > 0.6:
        sc["free_text"] = 0.85
    return sc


def _combine_pair(sem: str, sn: float, sv: float, is_num: bool, has_samples: bool) -> tuple[float, str | None]:
    if is_num and (
        sem in ("email", "url", "person_name", "free_text", "address", "company_name") or (sem == "phone" and sn == 0.0)
    ):
        return 0.02, None
    if sem in ("email", "phone", "ip_address", "url") and sn > 0.5 and has_samples and sv < 0.1:
        return 0.05, None
    if sv >= 0.5 and sn > 0:
        c, r = min(0.6 * sv + 0.4 * sn + 0.05, 1.0), f"dual_evidence({sem})"
    elif sv >= 0.8:
        c, r = (0.45 * sv if sem == "person_name" and sn == 0 else 0.85 * sv), f"value_pattern_dominant({sem})"
    elif sn >= 0.85 and (sv > 0.2 or not has_samples):
        c, r = 0.75 * sn, f"name_heuristic_dominant({sem})"
    elif sn > 0.5 and (sv > 0.2 or not has_samples):
        c, r = 0.5 * sn, f"name_heuristic_moderate({sem})"
    elif sv > 0.4:
        c, r = sv * 0.7, f"value_pattern_weak({sem})"
    else:
        c, r = max(sv * 0.4, sn * 0.2), f"weak({sem})"
    return (rc := round(c, 4)), (r if rc > 0.35 else None)


def _apply_junk_adjustments(best_type: str, best_conf: float, junk_stats: Any) -> tuple[str, float, list[str]]:
    if junk_stats is not None:
        jp = junk_stats.junk_percentage
        mult = (
            0.7
            if jp >= 50.0
            else (0.85 if jp >= 20.0 else (0.95 if jp >= 5.0 or junk_stats.control_char_count > 0 else 1.0))
        )
        best_conf = max(0.0, round(best_conf * mult, 4))
    if best_conf < 0.35:
        best_type, best_conf = "unknown", 0.0
    norms = get_recommended_normalizations(best_type)
    if junk_stats is not None:
        if (
            junk_stats.untrimmed_whitespace_count
            or junk_stats.leading_whitespace_count
            or junk_stats.trailing_whitespace_count
        ) and "trim" not in norms:
            norms.append("trim")
        if junk_stats.control_char_count > 0:
            norms.extend(nm for nm in ("collapse_spaces", "trim") if nm not in norms)
    return best_type, best_conf, norms


def suggest_semantic_type(
    column_name: str,
    dtype: str = "VARCHAR",
    sample_values: list[Any] | None = None,
    total_count: int = 0,
    distinct_count: int = 0,
    avg_length: float | None = None,
    top_frequencies: list[Any] | None = None,
    junk_stats: Any = None,
    cur: Any = None,
    source_name: str | None = None,
    seed: int = 42,
) -> SemanticSuggestion:
    if column_name.strip().lower() in {*su.TRUTH_COL_CANDIDATES, "rec_id", "__raw_rec_id"}:
        return SemanticSuggestion(
            column=column_name,
            suggested_type="ground_truth",
            confidence=1.0,
            matched_rules=["ground_truth_exclusion(G-16)"],
            scores={"ground_truth": 1.0},
        )
    samples = (
        list(sample_values)
        if sample_values is not None
        else ([f.value for f in top_frequencies] if top_frequencies else [])
    )
    if not samples and cur and source_name:
        with contextlib.suppress(Exception):
            ve, ce = su.escape_identifier(f"src_{source_name}"), su.escape_identifier(column_name)
            samples = [
                r[0]
                for r in cur.execute(
                    f"SELECT cast({ce} as varchar) FROM {ve} WHERE {ce} IS NOT NULL USING SAMPLE reservoir(100 ROWS) REPEATABLE ({int(seed)})"  # noqa: S608
                ).fetchall()
                if r[0] is not None
            ]
    ns, vs, is_num = (
        evaluate_column_name_heuristics(column_name),
        _score_values(samples, dtype, total_count, distinct_count, avg_length),
        is_numeric_type(dtype),
    )
    combined, rules = dict[str, float](), list[str]()
    for sem in sorted(set(NAME_HEURISTICS) | set(vs)):
        combined[sem], r = _combine_pair(sem, ns.get(sem, 0.0), vs.get(sem, 0.0), is_num, bool(samples))
        if r:
            rules.append(r)
    best_type, best_conf = (
        min(combined.items(), key=lambda x: (-x[1], _SEMANTIC_TIE_PRIORITY.get(x[0], 99), x[0]))
        if combined
        else ("unknown", 0.0)
    )
    best_type, best_conf, norms = _apply_junk_adjustments(best_type, best_conf, junk_stats)
    return SemanticSuggestion(
        column=column_name,
        suggested_type=best_type,
        confidence=best_conf,
        recommended_normalizations=norms,
        matched_rules=rules,
        scores=combined,
    )
