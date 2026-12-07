"""Document Groups + their grants to User Groups (ACCESS_CONTROL_DESIGN.md)."""
from fastapi import APIRouter, Depends, HTTPException
from starlette.responses import Response

from app.auth import ANONYMOUS_PRINCIPAL, Principal, get_current_principal
from app.document_groups import (
    create_document_group,
    deactivate_document_group,
    get_document_group,
    grant_association,
    is_group_reachable_by_user,
    list_all_document_groups,
    list_associations,
    list_visible_document_groups,
    reactivate_document_group,
    revoke_association,
    update_document_group_fields,
)
from app.schemas import (
    CreateDocumentGroupRequest,
    DocumentGroupAssociationRequest,
    DocumentGroupAssociationResponse,
    DocumentGroupResponse,
    UpdateDocumentGroupRequest,
)

router = APIRouter()


def _require_real_user(principal: Principal) -> None:
    """Same rule as app.routers.user_groups: creating/managing groups needs
    a real JWT-authenticated account, never a service key or the anonymous
    fallback (their synthetic ids aren't users, so they can't own anything)."""
    if principal.role == "service" or principal.id == ANONYMOUS_PRINCIPAL.id:
        raise HTTPException(status_code=403, detail="Group management requires a real, JWT-authenticated account")


def _get_group_or_404(group_id: str):
    group = get_document_group(group_id)
    if group is None:
        raise HTTPException(status_code=404, detail="Document group not found")
    return group


def _require_owner_or_admin(principal: Principal, group_id: str):
    """Edit/deactivate/association management: the group's owner, or Admin
    (unconditional override). The owner-less system "Default" group
    (owner_id=None) therefore stays admin-only."""
    _require_real_user(principal)
    group = _get_group_or_404(group_id)
    if principal.role != "admin" and (group.owner_id is None or group.owner_id != principal.id):
        raise HTTPException(status_code=403, detail="Only the group's owner or an admin may manage it")
    return group


def _document_group_response(group) -> DocumentGroupResponse:
    return DocumentGroupResponse(
        id=group.id,
        name=group.name,
        description=group.description,
        metadata=group.metadata_json,
        owner_id=group.owner_id,
        content_version=group.content_version,
        is_deactivated=group.is_deactivated,
        created_at=group.created_at,
        updated_at=group.updated_at,
    )


@router.post("/document-groups", response_model=DocumentGroupResponse, status_code=201)
def create_document_group_endpoint(
    request: CreateDocumentGroupRequest,
    principal: Principal = Depends(get_current_principal),
):
    _require_real_user(principal)
    try:
        group = create_document_group(
            request.name,
            request.description,
            request.metadata,
            created_by=principal.id,
            owner_id=principal.id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _document_group_response(group)


@router.get("/document-groups", response_model=list[DocumentGroupResponse])
def list_document_groups_endpoint(
    principal: Principal = Depends(get_current_principal),
):
    groups = (
        list_all_document_groups()
        if principal.role == "admin"
        else list_visible_document_groups(principal.id)
    )
    return [_document_group_response(g) for g in groups]


@router.get("/document-groups/{group_id}", response_model=DocumentGroupResponse)
def get_document_group_endpoint(
    group_id: str, principal: Principal = Depends(get_current_principal)
):
    group = _get_group_or_404(group_id)
    if (
        principal.role != "admin"
        and group.owner_id != principal.id
        and not is_group_reachable_by_user(principal.id, group_id)
    ):
        raise HTTPException(
            status_code=403, detail="You have no access to this Document Group"
        )
    return _document_group_response(group)


@router.patch("/document-groups/{group_id}", response_model=DocumentGroupResponse)
def update_document_group_endpoint(
    group_id: str,
    request: UpdateDocumentGroupRequest,
    principal: Principal = Depends(get_current_principal),
):
    _require_owner_or_admin(principal, group_id)
    try:
        group = update_document_group_fields(
            group_id,
            request.name,
            request.description,
            request.metadata,
            updated_by=principal.id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _document_group_response(group)


@router.post("/document-groups/{group_id}/deactivate", response_model=DocumentGroupResponse)
def deactivate_document_group_endpoint(
    group_id: str, principal: Principal = Depends(get_current_principal)
):
    _require_owner_or_admin(principal, group_id)
    try:
        group = deactivate_document_group(group_id, principal.id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _document_group_response(group)


@router.post("/document-groups/{group_id}/reactivate", response_model=DocumentGroupResponse)
def reactivate_document_group_endpoint(
    group_id: str, principal: Principal = Depends(get_current_principal)
):
    _require_owner_or_admin(principal, group_id)
    try:
        group = reactivate_document_group(group_id, principal.id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _document_group_response(group)


@router.post(
    "/document-groups/{group_id}/associations",
    response_model=DocumentGroupAssociationResponse,
    status_code=201,
)
def grant_document_group_association_endpoint(
    group_id: str,
    request: DocumentGroupAssociationRequest,
    principal: Principal = Depends(get_current_principal),
):
    _require_owner_or_admin(principal, group_id)
    try:
        association = grant_association(
            group_id, request.user_group_id, created_by=principal.id
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return DocumentGroupAssociationResponse.model_validate(
        association, from_attributes=True
    )


@router.get(
    "/document-groups/{group_id}/associations",
    response_model=list[DocumentGroupAssociationResponse],
)
def list_document_group_associations_endpoint(
    group_id: str, principal: Principal = Depends(get_current_principal)
):
    _require_owner_or_admin(principal, group_id)
    return [
        DocumentGroupAssociationResponse.model_validate(
            a, from_attributes=True
        )
        for a in list_associations(group_id)
    ]


@router.delete(
    "/document-groups/{group_id}/associations/{user_group_id}",
    status_code=204,
)
def revoke_document_group_association_endpoint(
    group_id: str,
    user_group_id: str,
    principal: Principal = Depends(get_current_principal),
):
    _require_owner_or_admin(principal, group_id)
    revoke_association(group_id, user_group_id, principal.id)
    return Response(status_code=204)
