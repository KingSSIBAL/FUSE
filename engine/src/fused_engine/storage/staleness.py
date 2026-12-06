"""Project pipeline stage staleness graph (G-05)."""

from __future__ import annotations

from typing import Any, Literal

from fused_engine.logging import _format_utc_z

StageName = Literal[
    "ingest", "normalize", "blocking", "comparisons", "training", "predict", "review", "dashboard", "outputs", "export"
]
DOWNSTREAM_DEPENDENTS: dict[StageName, tuple[StageName, ...]] = {
    "ingest": (
        "normalize",
        "blocking",
        "comparisons",
        "training",
        "predict",
        "review",
        "dashboard",
        "outputs",
        "export",
    ),
    "normalize": ("blocking", "comparisons", "training", "predict", "review", "dashboard", "outputs", "export"),
    "blocking": ("predict", "review", "dashboard", "outputs", "export"),
    "comparisons": ("training", "predict", "review", "dashboard", "outputs", "export"),
    "training": ("predict", "review", "dashboard", "outputs", "export"),
    "predict": ("review", "dashboard", "outputs", "export"),
    "review": ("dashboard", "outputs", "export"),
    "dashboard": (),
    "outputs": ("export",),
    "export": (),
}
DEFAULT_STALE_REASONS: dict[StageName, str] = {
    "ingest": "Source dataset modified",
    "normalize": "Normalization macros or libraries modified",
    "blocking": "Blocking rules modified",
    "comparisons": "Comparison levels modified",
    "training": "Active model or review round modified",
    "predict": "Predictions or clustering modified",
    "review": "Clerical review labels modified",
    "dashboard": "Evaluation metrics modified",
    "outputs": "Cluster outputs modified",
    "export": "Export configuration modified",
}
_STAGE_INIT = (
    ("ingest", "ready"),
    ("normalize", "not_started"),
    ("blocking", "not_started"),
    ("comparisons", "not_started"),
    ("training", "locked"),
    ("predict", "locked"),
    ("review", "locked"),
    ("dashboard", "locked"),
    ("outputs", "locked"),
    ("export", "locked"),
)
_UNLOCK_ON_DONE: dict[StageName, tuple[StageName, ...]] = {
    "ingest": ("normalize", "blocking", "comparisons"),
    "training": ("predict", "outputs", "export"),
    "predict": ("review", "dashboard", "outputs", "export"),
}


def default_stage_state() -> dict[str, dict[str, Any]]:
    return {k: {"status": st, "stale_reason": None, "stale_since": None} for k, st in _STAGE_INIT}


def _unlock_ready_stages(norm: dict[str, dict[str, Any]], stage: StageName) -> None:
    targets: tuple[StageName, ...] = _UNLOCK_ON_DONE.get(stage, ())
    if (
        not targets
        and stage in ("normalize", "blocking", "comparisons")
        and norm["blocking"]["status"] == "done"
        and norm["comparisons"]["status"] == "done"
    ):
        targets = ("training",)
    for nxt in targets:
        if norm[nxt]["status"] in ("not_started", "locked"):
            norm[nxt]["status"] = "ready"


class StalenessGraph:
    @staticmethod
    def ensure_initialized(state: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
        base = default_stage_state()
        for k, v in (state or {}).items():
            if isinstance(v, dict):
                st = str(v.get("status", base[k]["status"] if k in base else "stale"))
                base[k] = {"status": st, "stale_reason": v.get("stale_reason"), "stale_since": v.get("stale_since")}
        return base

    @classmethod
    def mark_stage_done(
        cls,
        state: dict[str, Any] | None,
        stage: StageName,
        *,
        invalidate_downstream: bool = False,
        reason: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        norm = cls.ensure_initialized(state)
        norm[stage] = {"status": "done", "stale_reason": None, "stale_since": None}
        if invalidate_downstream:
            norm = cls.invalidate_downstream(norm, stage, reason=reason)
        _unlock_ready_stages(norm, stage)
        return norm

    @classmethod
    def invalidate_downstream(
        cls, state: dict[str, Any] | None, edited_stage: StageName, *, reason: str | None = None
    ) -> dict[str, dict[str, Any]]:
        norm = cls.ensure_initialized(state)
        now_iso = _format_utc_z()
        msg = reason or DEFAULT_STALE_REASONS.get(edited_stage, "Upstream stage modified")
        for dep in DOWNSTREAM_DEPENDENTS.get(edited_stage, ()):
            if norm[dep]["status"] == "done":
                norm[dep] = {"status": "stale", "stale_reason": msg, "stale_since": now_iso}
        return norm
