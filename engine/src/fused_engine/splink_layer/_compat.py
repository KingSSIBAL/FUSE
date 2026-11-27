"""Single quarantine seam for all `splink.internals` imports and private Linker adapters."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.resources
import math
import threading
import uuid
from collections.abc import Iterator, MutableMapping
from typing import TYPE_CHECKING, Any, cast

import splink
import splink.blocking_analysis as ba
import splink.blocking_rule_library as brl
import splink.clustering as splink_clustering
import splink.comparison_level_library as cll
import splink.comparison_library as cl
import splink.exploratory as splink_exploratory
import splink.internals.accuracy as _acc
import splink.internals.charts as _charts
import splink.internals.exceptions as _exc
import splink.internals.html_utils as _html
import splink.internals.labelling_tool as _slt
import splink.internals.misc as _misc
import splink.internals.predict as _splink_predict
import splink.internals.vertically_concatenate as _vc
from splink.internals.blocking_rule_creator import BlockingRuleCreator as BlockingRuleCreator
from splink.internals.comparison_creator import ComparisonCreator as ComparisonCreator
from splink.internals.comparison_level import ComparisonLevel as ComparisonLevel
from splink.internals.comparison_level_creator import ComparisonLevelCreator as ComparisonLevelCreator
from splink.internals.dialects import SplinkDialect as SplinkDialect
from splink.internals.one_to_one_clustering import one_to_one_clustering as one_to_one_clustering
from splink.internals.pipeline import CTEPipeline as CTEPipeline
from splink.internals.splink_dataframe import SplinkDataFrame as SplinkDataFrame

if TYPE_CHECKING:
    import duckdb

AccuracyChart, PrecisionRecallChart = _charts.AccuracyChart, _charts.PrecisionRecallChart
CumulativeBlockingRuleComparisonsGeneratedChart = _charts.CumulativeBlockingRuleComparisonsGeneratedChart
ROCChart, ThresholdSelectionToolChart = _charts.ROCChart, _charts.ThresholdSelectionToolChart
EMTrainingException, SplinkException = _exc.EMTrainingException, _exc.SplinkException
EverythingEncoder, json_for_html = _misc.EverythingEncoder, _html.json_for_html
render_splink_html_template: Any = _html.render_html_template
truth_space_sqls = _acc.truth_space_table_from_labels_with_predictions_sqls
truth_space_table_from_labels_with_predictions_sqls = truth_space_sqls
predictions_from_sample_of_pairwise_labels_sql: Any = _acc.predictions_from_sample_of_pairwise_labels_sql
enqueue_df_concat_with_tf = _vc.enqueue_df_concat_with_tf
_PRIOR_PREDICT_LOCK = threading.Lock()
_ORIG_COMBINE: Any = getattr(_splink_predict, "_combine_prior_and_mws", None)


def linker_tf_column_names(linker: Any) -> list[str]:
    cols = getattr(getattr(linker, "_settings_obj", None), "_term_frequency_columns", None) or ()
    out: list[str] = []
    for c in cols:
        unq = c.unquote().name if callable(getattr(c, "unquote", None)) else getattr(c, "name", None)
        if isinstance(unq, str) and (clean := unq.strip().strip('"')):
            out.append(clean)
    return out


def register_linker_tf_lookup(linker: Any, con: duckdb.DuckDBPyConnection, tbl_or_rel: Any, col_name: str) -> Any:
    raw_con = getattr(con, "_raw", con)
    rel = raw_con.table(tbl_or_rel) if isinstance(tbl_or_rel, str) else tbl_or_rel
    tf_sdf = linker._db_api.register(rel, table_name=f"__splink__tf_{uuid.uuid4().hex[:8]}")
    return linker.table_management.register_term_frequency_lookup(tf_sdf, col_name)


def splink_version() -> str:
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        return importlib.metadata.version("splink")
    return str(getattr(splink, "__version__", "unknown"))


def verify_splink_compat() -> dict[str, Any]:
    gk = (
        "BlockingRuleCreator ComparisonCreator ComparisonLevel ComparisonLevelCreator "
        "CumulativeBlockingRuleComparisonsGeneratedChart "
        "SplinkDialect SplinkDataFrame CTEPipeline EverythingEncoder one_to_one_clustering "
        "truth_space_table_from_labels_with_predictions_sqls "
        "predictions_from_sample_of_pairwise_labels_sql "
        "enqueue_df_concat_with_tf"
    )
    req: dict[str, Any] = {k: globals().get(k) for k in gk.split()}
    mods = (
        ("splink", splink, "DuckDBAPI Linker SettingsCreator ColumnExpression"),
        ("splink.blocking_rule_library", brl, "CustomRule block_on"),
        ("splink.comparison_library", cl, "CustomComparison"),
        ("splink.comparison_level_library", cll, "CustomLevel"),
        ("splink.blocking_analysis", ba, "count_comparisons_from_blocking_rules chart_comparisons_from_blocking_rules n_largest_blocks"),
        ("splink.clustering", splink_clustering, "cluster_pairwise_predictions_at_threshold"),
        ("splink.exploratory", splink_exploratory, "completeness_chart profile_columns"),
    )
    for p, m, ks in mods:
        req.update({f"{p}.{a}": getattr(m, a, None) for a in ks.split()})
    if missing := [k for k, v in req.items() if v is None]:
        raise RuntimeError(f"Splink {splink_version()} missing symbols: {', '.join(missing)}")
    return {"compatible": True, "splink_version": splink_version(), "checked_symbols": sorted(req)}


def labelling_template_fragments(*, view_in_jupyter: bool = False, show_splink_predictions_in_interface: bool = False) -> dict[str, str]:
    p, lid = "show_splink_predictions_in_interface", "labels_in_textarea"
    pc = f'<div id="observablehq-{p}"></div>' if show_splink_predictions_in_interface else ""
    lt = f'<div id="observablehq-{lid}"></div>' if view_in_jupyter else ""
    pi = f'if (name === "viewof {p}") return new slt.Inspector(document.querySelector("#observablehq-{p}"));'
    li = f'if (name === "{lid}") return new slt.Inspector(document.querySelector("#observablehq-{lid}"));'
    ks = ("prediction_control", "labels_textarea", "prediction_inspector", "labels_inspector")
    return dict(zip(ks, (pc, lt, pi if pc else "", li if lt else ""), strict=True))


def read_splink_labelling_resource(asset_name: str) -> str:
    lt_p, js_p = "internals/files/labelling_tool", "internals/files/external_js"
    am = {"slt.js": f"{lt_p}/slt.js", "template.html": f"{lt_p}/template.html", "d3.js": f"{js_p}/d3@7.8.5", "stdlib.js": f"{js_p}/stdlib.js@5.8.3"}
    rel, pfx = am.get(asset_name, asset_name), ("d3@" if asset_name == "d3.js" else "stdlib.js@")
    try:
        if not callable(fn := getattr(_slt, "read_resource", None)):
            raise FileNotFoundError(rel)
        return str(fn(rel))
    except Exception:
        with contextlib.suppress(Exception):
            for e in importlib.resources.files("splink").joinpath(js_p).iterdir():
                if asset_name in ("d3.js", "stdlib.js") and e.name.startswith(pfx) and e.is_file():
                    return e.read_text(encoding="utf-8")
        raise


def safe_level_probabilities(lvl: Any, *, raw: bool = False) -> tuple[float | None, float | None]:
    def _p(v: Any) -> float | None:
        return float(v) if isinstance(v, (int, float)) and not math.isnan(v) else None

    if lvl.get("is_null_level") if isinstance(lvl, dict) else getattr(lvl, "is_null_level", False):
        return None, None
    if isinstance(lvl, dict):
        return _p(lvl.get("m_probability")), _p(lvl.get("u_probability"))
    pfx, out = ("_" if raw else ""), list[float | None]([None, None])
    for i, a in enumerate((f"{pfx}m_probability", f"{pfx}u_probability")):
        with contextlib.suppress(ValueError, AttributeError):
            out[i] = _p(getattr(lvl, a, None))
    return out[0], out[1]


def set_level_probability(lvl: Any, kind: str, value: float) -> None:
    setattr(lvl, f"_{kind}_probability", value)
    if isinstance(d := getattr(lvl, "_comparison_level_dict", None), dict):
        d[f"{kind}_probability"] = value


def get_linker_duckdb_con(linker: Any) -> duckdb.DuckDBPyConnection | None:
    api, ks = getattr(linker, "_db_api", None), ("duckdb_con", "_con", "con", "_connection")
    con = next((v for a in ks if (v := getattr(api, a, None)) is not None), None)
    return cast("duckdb.DuckDBPyConnection | None", con)


def drop_sdfs(*sdfs: Any, force: bool = False, evict_linker: Any = None) -> None:
    reg = getattr(getattr(evict_linker, "_db_api", None), "_registered_table_names", None)
    for s in sdfs:
        if s is not None:
            with contextlib.suppress(Exception):
                s.drop_table_from_database_and_remove_from_cache(force_non_splink_table=force)
            if isinstance(reg, set):
                reg -= {getattr(s, "templated_name", None), getattr(s, "physical_name", None)}
    cache = getattr(evict_linker, "_intermediate_table_cache", None)
    if cache is not None and "__splink__blocked_id_pairs" in cache:
        with contextlib.suppress(Exception):
            del cache["__splink__blocked_id_pairs"]


def splink_table_names(owner: Any) -> set[str]:
    """Tables a Splink db_api (or linker) made: tracked creations plus its auto-registered `__splink__*` inputs."""
    api = getattr(owner, "_db_api", owner)
    return set(getattr(api, "_created_tables", ())) | {n for n in getattr(api, "_registered_table_names", ()) if str(n).startswith("__splink__")}


def drop_created_tables(con: Any, owner: Any, keep: set[str] | frozenset[str] = frozenset()) -> None:
    """Drop only what this db_api created since `keep` was snapshotted; never sweep `__splink__%` on the shared DB.

    Splink also makes untracked siblings (`__splink__bridges_<h>`) that share the hash suffix of a tracked table.
    """
    raw = getattr(con, "_raw", con)
    api = getattr(owner, "_db_api", owner)
    made = splink_table_names(api) - keep
    sfx = {n.rsplit("_", 1)[-1] for n in set(getattr(api, "_created_tables", ())) - keep}
    with contextlib.suppress(Exception):
        made |= {t for (t,) in raw.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '\\_\\_splink\\_\\_%' ESCAPE '\\'").fetchall() if t.rsplit("_", 1)[-1] in sfx}
    for n in made:
        for kind in ("TABLE", "VIEW"):
            with contextlib.suppress(Exception):
                raw.execute(f'DROP {kind} IF EXISTS "{str(n).replace(chr(34), chr(34) * 2)}"')
    if isinstance(cache := getattr(owner, "_intermediate_table_cache", None), MutableMapping):
        for k in [k for k, v in cache.items() if getattr(v, "physical_name", None) in made]:
            with contextlib.suppress(Exception):
                del cache[k]
    for s_attr in ("_created_tables", "_registered_table_names"):
        if isinstance(reg := getattr(api, s_attr, None), set):
            reg -= made


@contextlib.contextmanager
def override_retain_columns(linker: Any, **kw: bool) -> Iterator[None]:
    so: Any = getattr(linker, "_settings_obj", None)
    pairs = (("_retain_matching_columns", "retain_matching"), ("_retain_intermediate_calculation_columns", "retain_intermediate"))
    prev = {a: getattr(so, a, None) for a, _ in pairs}
    with contextlib.suppress(Exception):
        for a, k in pairs:
            setattr(so, a, kw[k])
    try:
        yield
    finally:
        with contextlib.suppress(Exception):
            for a, pv in prev.items():
                if pv is not None:
                    setattr(so, a, pv)


@contextlib.contextmanager
def prior_only_prediction_guard(linker: Any = None) -> Iterator[None]:
    comps = getattr(getattr(linker, "_settings_obj", None), "comparisons", None)
    if _ORIG_COMBINE is None or not hasattr(_splink_predict, "_combine_prior_and_mws") or comps:
        yield
        return

    def _comb(prior: float, mw_terms: list[str], sql_dialect: Any) -> tuple[str, str]:
        if not mw_terms:
            mw = f"cast({_misc.prob_to_match_weight(prior)} as float8)"
            mp = f"CASE WHEN ({mw}) >= 0 THEN 1.0 / (1.0 + POWER(cast(2 as float8), -({mw}))) ELSE POWER(cast(2 as float8), ({mw})) / (1.0 + POWER(cast(2 as float8), ({mw}))) END"
            return mw, mp
        return cast("tuple[str, str]", _ORIG_COMBINE(prior, mw_terms, sql_dialect))

    with _PRIOR_PREDICT_LOCK:
        prev = getattr(_splink_predict, "_combine_prior_and_mws", None)
        _splink_predict._combine_prior_and_mws = _comb
        try:
            yield
        finally:
            if prev is not None:
                _splink_predict._combine_prior_and_mws = prev
