"""Health check + login/me - the two auth-adjacent routes that aren't
group/user management (see app.routers.user_groups for that)."""
from fastapi import APIRouter, Depends, HTTPException

from app.auth import Principal, create_access_token, get_current_principal
from app.config import settings
from app.qdrant_store import get_qdrant_client
from app.schemas import LoginRequest, MeResponse, TokenResponse
from app.users import authenticate_user, get_user_by_id

router = APIRouter()


@router.get("/health")
def health():
    try:
        get_qdrant_client().get_collection(collection_name=settings.qdrant_collection)
        return {"status": "ok"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Qdrant unavailable: {exc}")


@router.post("/auth/login", response_model=TokenResponse)
def login(request: LoginRequest):
    user = authenticate_user(request.email, request.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_access_token(user)
    return TokenResponse(access_token=token, role=user.role)


@router.get("/auth/me", response_model=MeResponse)
def me(principal: Principal = Depends(get_current_principal)):
    user = get_user_by_id(principal.id) if principal.role != "service" else None
    if user is None:
        return MeResponse(id=principal.id, email=principal.email, role=principal.role)
    return MeResponse(id=user.id, email=user.email, role=user.role)
