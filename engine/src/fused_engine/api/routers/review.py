"""Review router coordinator assembling focused review submodules (PA1-A6-02)."""

from __future__ import annotations

from fastapi import APIRouter

from fused_engine.api.routers.review_common import invalidate_label_stages as invalidate_label_stages
from fused_engine.api.routers.review_common import split_pair_id as split_pair_id
from fused_engine.api.routers.review_labels import import_labels as import_labels
from fused_engine.api.routers.review_labels import router as _labels_router
from fused_engine.api.routers.review_labels import submit_label as submit_label
from fused_engine.api.routers.review_oracle import auto_label_round as auto_label_round
from fused_engine.api.routers.review_oracle import export_round_worksheet as export_round_worksheet
from fused_engine.api.routers.review_oracle import router as _oracle_router
from fused_engine.api.routers.review_rounds import create_label_set as create_label_set
from fused_engine.api.routers.review_rounds import create_review_round as create_review_round
from fused_engine.api.routers.review_rounds import dedup_and_format_batch as dedup_and_format_batch
from fused_engine.api.routers.review_rounds import holdout_sample as holdout_sample
from fused_engine.api.routers.review_rounds import list_label_sets as list_label_sets
from fused_engine.api.routers.review_rounds import list_review_rounds as list_review_rounds
from fused_engine.api.routers.review_rounds import retrain_round as retrain_round
from fused_engine.api.routers.review_rounds import router as _rounds_router
from fused_engine.api.routers.review_rounds import update_round_cursor as update_round_cursor
from fused_engine.api.routers.review_tickets import TicketStore as TicketStore
from fused_engine.api.routers.review_tickets import get_tool_page as get_tool_page
from fused_engine.api.routers.review_tickets import issue_tool_ticket as issue_tool_ticket
from fused_engine.api.routers.review_tickets import router as _tickets_router
from fused_engine.api.routers.review_tickets import store_identity as store_identity
from fused_engine.api.routers.review_tickets import ticket_store as ticket_store
from fused_engine.cluster.runner import verify_truth_cluster_cardinality as verify_truth_cluster_cardinality
from fused_engine.jobs.manager import job_manager as job_manager
from fused_engine.review import sample_review_batch_cte as sample_review_batch_cte
from fused_engine.splink_layer.slt_scoring import score_pairs_wide as score_pairs_wide

router = APIRouter()
for _sub in (_rounds_router, _oracle_router, _labels_router, _tickets_router):
    router.include_router(_sub)

__all__ = [
    "TicketStore",
    "auto_label_round",
    "create_label_set",
    "create_review_round",
    "dedup_and_format_batch",
    "export_round_worksheet",
    "get_tool_page",
    "holdout_sample",
    "import_labels",
    "invalidate_label_stages",
    "issue_tool_ticket",
    "job_manager",
    "list_label_sets",
    "list_review_rounds",
    "retrain_round",
    "router",
    "sample_review_batch_cte",
    "score_pairs_wide",
    "split_pair_id",
    "store_identity",
    "submit_label",
    "ticket_store",
    "update_round_cursor",
    "verify_truth_cluster_cardinality",
]
