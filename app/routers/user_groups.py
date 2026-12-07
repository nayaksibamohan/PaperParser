"""User Groups + onboarding requests (ACCESS_CONTROL_DESIGN.md)."""
from fastapi import APIRouter, Depends, HTTPException
from starlette.responses import Response

from app.auth import ANONYMOUS_PRINCIPAL, Principal, get_current_principal, require_admin
from app.schemas import (
    AddGroupMemberRequest,
    ApproveOnboardingRequest,
    CreateOnboardingRequest,
    CreateUserGroupRequest,
    OnboardingDecisionRequest,
    OnboardingRequestResponse,
    TransferOwnershipRequest,
    UpdateUserGroupRequest,
    UserGroupDetailResponse,
    UserGroupMemberResponse,
    UserGroupResponse,
    UserGroupSummary,
)
from app.user_groups import (
    add_member,
    approve_onboarding_request,
    create_onboarding_request,
    create_user_group,
    deactivate_group,
    get_group,
    get_group_roster,
    list_all_groups,
    list_my_groups,
    list_onboarding_requests_for_group,
    list_pending_onboarding_requests,
    reject_onboarding_request,
    remove_member,
    transfer_ownership,
    update_group_fields,
)

router = APIRouter()


def _require_real_user(principal: Principal) -> None:
    """Group/association management endpoints are restricted to real,
    JWT-authenticated principals - a service principal's synthetic id is
    never written into an audit created_by/updated_by/deactivated_by
    column (sec.9). Checked by identity, not role: the anonymous fallback
    principal's role ("user") is indistinguishable from a real account's."""
    if principal.role == "service" or principal.id == ANONYMOUS_PRINCIPAL.id:
        raise HTTPException(status_code=403, detail="Group management requires a real, JWT-authenticated account")


def _user_group_response(group) -> UserGroupResponse:
    return UserGroupResponse(
        id=group.id,
        name=group.name,
        description=group.description,
        owner_id=group.owner_id,
        is_deactivated=group.is_deactivated,
        created_at=group.created_at,
        updated_at=group.updated_at,
    )


def _is_owner_or_admin(group, principal: Principal) -> bool:
    return principal.role == "admin" or group.owner_id == principal.id


@router.post("/user-groups", response_model=UserGroupResponse, status_code=201)
def create_user_group_endpoint(request: CreateUserGroupRequest, principal: Principal = Depends(get_current_principal)):
    _require_real_user(principal)
    try:
        group = create_user_group(request.name, request.description, owner_id=principal.id, created_by=principal.id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _user_group_response(group)


@router.get("/user-groups", response_model=list[UserGroupSummary])
def list_user_groups_endpoint(principal: Principal = Depends(get_current_principal)):
    return [UserGroupSummary(id=g.id, name=g.name, owner_id=g.owner_id) for g in list_my_groups(principal.id)]


@router.get("/admin/user-groups", response_model=list[UserGroupResponse])
def list_admin_user_groups_endpoint(principal: Principal = Depends(require_admin)):
    return [_user_group_response(g) for g in list_all_groups()]


@router.get("/user-groups/{group_id}", response_model=UserGroupDetailResponse)
def get_user_group_endpoint(group_id: str, principal: Principal = Depends(get_current_principal)):
    group = get_group(group_id)
    if group is None:
        raise HTTPException(status_code=404, detail="Group not found")
    if not _is_owner_or_admin(group, principal):
        raise HTTPException(status_code=403, detail="Only the group's owner or an admin may view its roster")
    members = [UserGroupMemberResponse(**row) for row in get_group_roster(group_id)]
    return UserGroupDetailResponse(**_user_group_response(group).model_dump(), members=members)


@router.patch("/user-groups/{group_id}", response_model=UserGroupResponse)
def update_user_group_endpoint(
    group_id: str, request: UpdateUserGroupRequest, principal: Principal = Depends(get_current_principal)
):
    _require_real_user(principal)
    group = get_group(group_id)
    if group is None:
        raise HTTPException(status_code=404, detail="Group not found")
    if not _is_owner_or_admin(group, principal):
        raise HTTPException(status_code=403, detail="Only the group's owner or an admin may edit it")
    try:
        updated = update_group_fields(group_id, request.name, request.description, updated_by=principal.id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _user_group_response(updated)


@router.post("/user-groups/{group_id}/deactivate", response_model=UserGroupResponse)
def deactivate_user_group_endpoint(group_id: str, principal: Principal = Depends(get_current_principal)):
    _require_real_user(principal)
    try:
        group = deactivate_group(group_id, principal.id, actor_is_admin=principal.role == "admin")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _user_group_response(group)


@router.post("/user-groups/{group_id}/transfer-ownership", response_model=UserGroupResponse)
def transfer_ownership_endpoint(
    group_id: str, request: TransferOwnershipRequest, principal: Principal = Depends(get_current_principal)
):
    _require_real_user(principal)
    try:
        group = transfer_ownership(group_id, request.new_owner_id, principal.id, actor_is_admin=principal.role == "admin")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _user_group_response(group)


@router.post("/user-groups/{group_id}/members", status_code=204)
def add_group_member_endpoint(
    group_id: str, request: AddGroupMemberRequest, principal: Principal = Depends(get_current_principal)
):
    _require_real_user(principal)
    group = get_group(group_id)
    if group is None:
        raise HTTPException(status_code=404, detail="Group not found")
    if not _is_owner_or_admin(group, principal):
        raise HTTPException(status_code=403, detail="Only the group's owner or an admin may add members")
    try:
        add_member(group_id, request.user_id, principal.id, actor_is_admin=principal.role == "admin")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return Response(status_code=204)


@router.delete("/user-groups/{group_id}/members/{user_id}", status_code=204)
def remove_group_member_endpoint(group_id: str, user_id: str, principal: Principal = Depends(get_current_principal)):
    _require_real_user(principal)
    group = get_group(group_id)
    if group is None:
        raise HTTPException(status_code=404, detail="Group not found")
    if not _is_owner_or_admin(group, principal):
        raise HTTPException(status_code=403, detail="Only the group's owner or an admin may remove members")
    try:
        remove_member(group_id, user_id, principal.id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return Response(status_code=204)


@router.post("/onboarding-requests", response_model=OnboardingRequestResponse, status_code=201)
def create_onboarding_request_endpoint(
    request: CreateOnboardingRequest, principal: Principal = Depends(get_current_principal)
):
    _require_real_user(principal)
    try:
        onboarding_request = create_onboarding_request(principal.id, request.target_email, request.target_user_group_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return OnboardingRequestResponse.model_validate(onboarding_request, from_attributes=True)


@router.get("/onboarding-requests", response_model=list[OnboardingRequestResponse])
def list_pending_onboarding_requests_endpoint(principal: Principal = Depends(require_admin)):
    return [OnboardingRequestResponse.model_validate(r, from_attributes=True) for r in list_pending_onboarding_requests()]


@router.get("/user-groups/{group_id}/onboarding-requests", response_model=list[OnboardingRequestResponse])
def list_group_onboarding_requests_endpoint(group_id: str, principal: Principal = Depends(get_current_principal)):
    group = get_group(group_id)
    if group is None:
        raise HTTPException(status_code=404, detail="Group not found")
    if not _is_owner_or_admin(group, principal):
        raise HTTPException(status_code=403, detail="Only the group's owner or an admin may view its requests")
    return [
        OnboardingRequestResponse.model_validate(r, from_attributes=True)
        for r in list_onboarding_requests_for_group(group_id)
    ]


@router.post("/onboarding-requests/{request_id}/approve", response_model=OnboardingRequestResponse)
def approve_onboarding_request_endpoint(
    request_id: str, request: ApproveOnboardingRequest, principal: Principal = Depends(require_admin)
):
    try:
        onboarding_request, _user = approve_onboarding_request(request_id, principal.id, request.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return OnboardingRequestResponse.model_validate(onboarding_request, from_attributes=True)


@router.post("/onboarding-requests/{request_id}/reject", response_model=OnboardingRequestResponse)
def reject_onboarding_request_endpoint(
    request_id: str, request: OnboardingDecisionRequest, principal: Principal = Depends(require_admin)
):
    try:
        onboarding_request = reject_onboarding_request(request_id, principal.id, request.decision_notes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return OnboardingRequestResponse.model_validate(onboarding_request, from_attributes=True)
