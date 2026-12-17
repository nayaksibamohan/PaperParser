"""Admin: user management + an unscoped, everyone's-data view of
documents/sessions/costs. Every route below is gated by require_admin
(403 for any non-admin principal) - this is the only place in the API
where ownership scoping is deliberately bypassed, and only for an admin.
"""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError

from app import cost_budget, dlq, outbox, reconcile, refresh_tokens
from app.auth import Principal, require_admin
from app.aws_clients import build_s3_client, build_sqs_client
from app.config import settings
from app.doc_status import list_all_documents
from app.logging_config import get_logger
from app.qdrant_store import get_qdrant_client
from app.query_sessions import get_admin_cost_summary, list_all_sessions
from app.routers.documents import _document_response
from app.schemas import (
    AdminCostSummaryResponse,
    AdminUserResponse,
    CreateUserRequest,
    DocumentResponse,
    SessionResponse,
    UpdateUserRequest,
)
from app.user_groups import add_member, get_group, on_user_deactivated
from app.users import create_user, get_user_by_email, get_user_by_id, list_users, update_user

logger = get_logger(__name__)

router = APIRouter()


@router.get("/admin/users", response_model=list[AdminUserResponse])
def list_admin_users(principal: Principal = Depends(require_admin)):
    return [AdminUserResponse.model_validate(u, from_attributes=True) for u in list_users()]


@router.post("/admin/users", response_model=AdminUserResponse, status_code=201)
def create_admin_user(request: CreateUserRequest, principal: Principal = Depends(require_admin)):
    if get_user_by_email(request.email) is not None:
        raise HTTPException(status_code=409, detail="A user with this email already exists")

    target_group = None
    if request.user_group_id is not None:
        target_group = get_group(request.user_group_id)
        if target_group is None or target_group.is_deactivated:
            raise HTTPException(status_code=400, detail="Named User Group not found or inactive")

    try:
        user = create_user(request.email, request.password, role=request.role, created_by=principal.id)
    except IntegrityError:
        # A concurrent request for the same email won the race between the
        # check above and this insert (users.email has a real unique
        # constraint) - report it the same way the check above would,
        # instead of an unhandled 500.
        raise HTTPException(status_code=409, detail="A user with this email already exists")

    # No group is auto-created for a new user. They join the named group if
    # one was given; otherwise they start with no groups and get access when
    # an owner/admin adds them to one (or they create their own).
    if target_group is not None:
        add_member(target_group.id, user.id, principal.id, actor_is_admin=True)

    return AdminUserResponse.model_validate(user, from_attributes=True)


@router.post("/admin/users/{user_id}/revoke-sessions", status_code=204)
def revoke_user_sessions(user_id: str, principal: Principal = Depends(require_admin)):
    """Signs a user out everywhere: every refresh token is revoked and every
    access token issued so far stops working. (For a compromised account; a
    deactivated or re-roled account gets this automatically.)"""
    if get_user_by_id(user_id) is None:
        raise HTTPException(status_code=404, detail="User not found")
    refresh_tokens.revoke_all_for_user(user_id, "admin_revoked")
    logger.warning("admin_revoked_user_sessions", extra={"admin_id": principal.id, "user_id": user_id})


class LlmKillSwitchRequest(BaseModel):
    enabled: bool


@router.get("/admin/llm-kill-switch")
def get_llm_kill_switch(principal: Principal = Depends(require_admin)):
    return {"enabled": cost_budget.kill_switch_active(), "forced_by_environment": settings.llm_kill_switch}


@router.put("/admin/llm-kill-switch")
def set_llm_kill_switch(request: LlmKillSwitchRequest, principal: Principal = Depends(require_admin)):
    """Refuses (or resumes) every LLM-backed request - /ask*, /search, uploads -
    across all API replicas (stored in Redis). Meant for a runaway-cost incident.
    Cannot override LLM_KILL_SWITCH=true set in the environment."""
    cost_budget.set_kill_switch(request.enabled)
    logger.warning("admin_toggled_llm_kill_switch", extra={"admin_id": principal.id, "enabled": request.enabled})
    return {"enabled": cost_budget.kill_switch_active(), "forced_by_environment": settings.llm_kill_switch}


@router.patch("/admin/users/{user_id}", response_model=AdminUserResponse)
def update_admin_user(user_id: str, request: UpdateUserRequest, principal: Principal = Depends(require_admin)):
    target = get_user_by_id(user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="User not found")

    # The system must never end up with zero active admins - no remaining
    # principal could undo that short of scripts/create_admin.py against
    # the raw DB. Checking only the CALLER's own id is not enough: two
    # admins can cross-demote each other (A demotes B, then B - still
    # holding its own unexpired JWT, since role claims aren't re-checked
    # against the DB until the token expires - demotes A) and neither
    # individual call ever targets its own id. Instead, block any update
    # that would remove the LAST currently-active admin, regardless of
    # who's making the call or who the target is.
    demoting = request.role is not None and request.role != "admin"
    deactivating = request.is_active is False
    if target.role == "admin" and target.is_active and (demoting or deactivating):
        active_admin_count = sum(1 for u in list_users() if u.role == "admin" and u.is_active)
        if active_admin_count <= 1:
            raise HTTPException(status_code=400, detail="Cannot remove the last active admin")

    user = update_user(user_id, is_active=request.is_active, role=request.role)

    # Deactivating a User Cascades: memberships go inactive, groups they
    # owned transfer to the longest-active admin, and their pending
    # OnboardingRequests are rejected (ACCESS_CONTROL_DESIGN.md sec.6) -
    # distinct from the last-active-admin invariant enforced above.
    if deactivating:
        on_user_deactivated(user_id, principal.id)

    return AdminUserResponse.model_validate(user, from_attributes=True)


@router.get("/admin/documents", response_model=list[DocumentResponse])
def list_admin_documents(principal: Principal = Depends(require_admin)):
    return [_document_response(d, principal) for d in list_all_documents()]


@router.get("/admin/sessions", response_model=list[SessionResponse])
def list_admin_sessions(principal: Principal = Depends(require_admin)):
    return [SessionResponse.model_validate(s, from_attributes=True) for s in list_all_sessions()]


@router.get("/admin/costs", response_model=AdminCostSummaryResponse)
def get_admin_costs(principal: Principal = Depends(require_admin)):
    return AdminCostSummaryResponse(**get_admin_cost_summary())


def _run_eval_in_background() -> None:
    from eval.run_eval import run_all_once

    try:
        run_all_once()
    except Exception:
        # run_all_once already catches/logs each of the three scripts'
        # individual failures internally - this is a final backstop so an
        # unexpected error in the BackgroundTask itself doesn't vanish
        # silently (FastAPI logs a BackgroundTask exception, but only to
        # stderr, not through this app's structured logger).
        logger.exception("admin_triggered_eval_run_failed")


@router.post("/admin/eval/run", status_code=202)
def trigger_eval_run(background_tasks: BackgroundTasks, principal: Principal = Depends(require_admin)):
    """Runs evaluate_retrieval/evaluate_generation/evaluate_tables on demand
    (eval/run_eval.py) instead of on a fixed schedule - see that module's
    docstring. Returns immediately (202 Accepted); the run itself can take
    long enough (real retrieval/generation calls against every eval-set
    question) that blocking the request would risk a client/proxy timeout.
    Progress and results land in eval_history.jsonl and this process's logs,
    the same place a manually-run `python eval/run_eval.py` would leave them
    - there is no separate status-polling endpoint yet.
    """
    background_tasks.add_task(_run_eval_in_background)
    logger.info("admin_triggered_eval_run", extra={"triggered_by": principal.id})
    return {"status": "started"}


# ---------------------------------------------------------------------------
# Ingestion reliability: dead-letter queue, cleanup outbox, reconciliation.
# (CLI equivalents: python -m app.dlq / app.outbox / app.reconcile - see
# docs/runbooks/ingestion-reliability.md)
# ---------------------------------------------------------------------------


class DlqActionRequest(BaseModel):
    object_key: str | None = None
    limit: int | None = Field(default=None, ge=1, le=1000)
    # purge deletes messages for good; it only runs with an explicit confirm.
    confirm: bool = False


def _queue_urls(sqs_client) -> tuple[str, str]:
    main_url = dlq.get_queue_url(sqs_client, settings.sqs_queue_name)
    dlq_url = dlq.get_queue_url(sqs_client, settings.sqs_dlq_name)
    if main_url is None or dlq_url is None:
        raise HTTPException(status_code=503, detail="Ingestion queues are not available")
    return main_url, dlq_url


@router.get("/admin/dlq")
def get_dead_letter_queue(limit: int = 20, principal: Principal = Depends(require_admin)):
    """Queue depths plus the first `limit` dead-lettered messages (which paper,
    how many attempts, when it was first sent). Listing hides the messages for
    a few seconds - SQS has no read-only peek."""
    sqs_client = build_sqs_client()
    main_url, dlq_url = _queue_urls(sqs_client)
    messages = dlq.peek(sqs_client, dlq_url, limit=max(1, min(limit, 100)))
    return {
        "main": dlq.queue_depths(sqs_client, main_url),
        "dlq": dlq.queue_depths(sqs_client, dlq_url),
        "messages": [m.public() for m in messages],
    }


@router.post("/admin/dlq/replay")
def replay_dead_letter_queue(request: DlqActionRequest, principal: Principal = Depends(require_admin)):
    sqs_client = build_sqs_client()
    main_url, dlq_url = _queue_urls(sqs_client)
    result = dlq.replay(sqs_client, main_url, dlq_url, object_key=request.object_key, limit=request.limit)
    logger.warning("admin_dlq_replay", extra={"by": principal.id, "done": result.done, "object_key": request.object_key})
    return {"replayed": result.done, "errors": result.errors, "object_keys": result.object_keys}


@router.post("/admin/dlq/purge")
def purge_dead_letter_queue(request: DlqActionRequest, principal: Principal = Depends(require_admin)):
    if not request.confirm:
        raise HTTPException(status_code=400, detail="Purging deletes messages permanently; send confirm=true")
    sqs_client = build_sqs_client()
    _, dlq_url = _queue_urls(sqs_client)
    result = dlq.purge(sqs_client, dlq_url, object_key=request.object_key, limit=request.limit)
    logger.warning("admin_dlq_purge", extra={"by": principal.id, "done": result.done, "object_key": request.object_key})
    return {"purged": result.done, "errors": result.errors, "object_keys": result.object_keys}


@router.get("/admin/outbox")
def get_cleanup_outbox(principal: Principal = Depends(require_admin)):
    """Cross-store cleanup still owed (pending) or given up on (dead)."""
    return outbox.status()


@router.post("/admin/outbox/retry-dead")
def retry_dead_cleanup(object_key: str | None = None, principal: Principal = Depends(require_admin)):
    revived = outbox.retry_dead(object_key)
    logger.warning("admin_outbox_retry_dead", extra={"by": principal.id, "revived": revived})
    return {"revived": revived}


@router.post("/admin/reconcile")
def run_reconciliation(repair: bool = False, principal: Principal = Depends(require_admin)):
    """Compares Postgres, Qdrant and S3 and reports what disagrees. With
    repair=true it also enqueues the cleanup / re-ingestion that is safe to
    do. Reads every key in the bucket and every paper in the vector index, so
    on a large corpus prefer the CLI (python -m app.reconcile)."""
    sqs_client = build_sqs_client()
    report = reconcile.run_exclusive(
        s3_client=build_s3_client(),
        qdrant_client=get_qdrant_client(),
        sqs_client=sqs_client,
        main_queue_url=dlq.get_queue_url(sqs_client, settings.sqs_queue_name),
        repair=repair,
    )
    if report is None:
        raise HTTPException(status_code=409, detail="A reconciliation is already running")
    logger.warning("admin_reconcile", extra={"by": principal.id, "repair": repair, "findings": report.total_findings})
    return report.as_dict()
