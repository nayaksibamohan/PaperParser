"""Admin: user management + an unscoped, everyone's-data view of
documents/sessions/costs. Every route below is gated by require_admin
(403 for any non-admin principal) - this is the only place in the API
where ownership scoping is deliberately bypassed, and only for an admin.
"""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.exc import IntegrityError

from app.auth import Principal, require_admin
from app.doc_status import list_all_documents
from app.logging_config import get_logger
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
from app.user_groups import add_member, create_user_group, get_group, on_user_deactivated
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

    # Every user belongs to at least one User Group immediately
    # (ACCESS_CONTROL_DESIGN.md sec.3): either the named existing group, or
    # a brand-new personal group owned by the new user.
    if target_group is not None:
        add_member(target_group.id, user.id, principal.id, actor_is_admin=True)
    else:
        create_user_group(f"{user.email}'s group", None, owner_id=user.id, created_by=principal.id)

    return AdminUserResponse.model_validate(user, from_attributes=True)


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
