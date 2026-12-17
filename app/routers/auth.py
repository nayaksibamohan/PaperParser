"""Health check + the session endpoints: login, refresh, logout, logout-all, me.

Session model (see app.refresh_tokens for the details):

  POST /auth/login    email+password -> {access_token (15 min)} in the body and
                      a rotating refresh token in an HttpOnly cookie.
  POST /auth/refresh  cookie -> a new access token AND a new refresh cookie; the
                      presented refresh token is spent. Replaying a spent one
                      revokes the whole session.
  POST /auth/logout   ends this session (refresh tokens + the access token).
  POST /auth/logout-all   ends every session of the caller.

The refresh cookie is HttpOnly (page JavaScript, so an XSS payload, cannot read
it), SameSite=Strict, scoped to /auth, and Secure over https. Because a cookie
is sent automatically, the two endpoints that accept it also refuse any request
whose Origin header names a different site (CSRF defence in depth).
"""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from starlette.responses import JSONResponse

from app import cost_budget, login_throttle, refresh_tokens
from app.auth import Principal, create_access_token, get_current_principal, peek_session_id
from app.client_ip import client_ip
from app.config import settings
from app.logging_config import get_logger
from app.qdrant_store import get_qdrant_client
from app.schemas import LoginRequest, MeResponse, TokenResponse, UsageResponse
from app.users import authenticate_user, get_user_by_id

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health")
def health():
    try:
        get_qdrant_client().get_collection(collection_name=settings.qdrant_collection)
        return {"status": "ok"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Qdrant unavailable: {exc}")


def _cookie_kwargs() -> dict:
    return {
        "httponly": True,
        "secure": settings.refresh_cookie_secure,
        "samesite": settings.refresh_cookie_samesite,
        "path": settings.refresh_cookie_path,
    }


def _set_refresh_cookie(response: Response, issued: refresh_tokens.IssuedRefreshToken) -> None:
    max_age = max(1, int((issued.expires_at - datetime.now(timezone.utc)).total_seconds()))
    response.set_cookie(settings.refresh_cookie_name, issued.token, max_age=max_age, **_cookie_kwargs())


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(settings.refresh_cookie_name, **_cookie_kwargs())


def _unauthorized(detail: str, *, clear_cookie: bool) -> JSONResponse:
    """A 401 that can also delete the cookie. (A raised HTTPException cannot
    carry headers set on an injected Response, so build the response directly.)"""
    response = JSONResponse(status_code=401, content={"detail": detail})
    if clear_cookie:
        _clear_refresh_cookie(response)
    return response


def _enforce_same_origin(request: Request) -> None:
    """A browser always sends Origin on a cross-site POST. If it is present and
    is not our frontend, this request was not made by our SPA - reject it before
    the cookie is even looked at. Requests without Origin (curl, server-to-server)
    are not CSRF-able, since only a browser attaches cookies unprompted."""
    origin = request.headers.get("origin")
    if origin is not None and origin != settings.frontend_origin:
        logger.warning("auth_cross_origin_request_refused", extra={"origin": origin})
        raise HTTPException(status_code=403, detail="Cross-origin request refused")


def _token_response(user, issued: refresh_tokens.IssuedRefreshToken) -> TokenResponse:
    return TokenResponse(
        access_token=create_access_token(user, session_id=issued.family_id),
        role=user.role,
        expires_in=settings.jwt_access_token_expire_minutes * 60,
    )


@router.post("/auth/login", response_model=TokenResponse)
def login(request: LoginRequest, http_request: Request, response: Response):
    ip = client_ip(http_request)
    # Before any password work: a throttled caller costs us one counter read.
    login_throttle.check_allowed(request.email, ip)

    user = authenticate_user(request.email, request.password)
    if user is None:
        login_throttle.record_failure(request.email, ip)
        raise HTTPException(status_code=401, detail="Invalid email or password")

    login_throttle.record_success(request.email)
    issued = refresh_tokens.start_session(user.id)
    _set_refresh_cookie(response, issued)
    return _token_response(user, issued)


@router.post("/auth/refresh", response_model=TokenResponse)
def refresh(http_request: Request, response: Response):
    _enforce_same_origin(http_request)
    cookie = http_request.cookies.get(settings.refresh_cookie_name)
    if not cookie:
        return _unauthorized("Not signed in", clear_cookie=False)

    try:
        rotated = refresh_tokens.rotate(cookie)
    except refresh_tokens.RefreshError as exc:
        # A race with another tab is not a reason to wipe the cookie: that tab's
        # response is about to deliver the new one.
        return _unauthorized("Session expired, sign in again", clear_cookie=exc.reason != refresh_tokens.REASON_REUSE_GRACE)

    _set_refresh_cookie(response, rotated.issued)
    return _token_response(rotated.user, rotated.issued)


@router.post("/auth/logout", status_code=204)
def logout(http_request: Request, authorization: str | None = Header(default=None)):
    """Works with an expired access token and with no token at all (cookie only):
    signing out must never fail because the session already lapsed."""
    _enforce_same_origin(http_request)
    cookie = http_request.cookies.get(settings.refresh_cookie_name)
    revoked_family = refresh_tokens.revoke_family_for_token(cookie) if cookie else None
    sid = peek_session_id(authorization)
    if sid and sid != revoked_family:
        refresh_tokens.revoke_family(sid, "logout")
    response = Response(status_code=204)
    _clear_refresh_cookie(response)
    return response


@router.post("/auth/logout-all", status_code=204)
def logout_all(http_request: Request, principal: Principal = Depends(get_current_principal)):
    _enforce_same_origin(http_request)
    if principal.role != "service" and principal.id != "anonymous":
        refresh_tokens.revoke_all_for_user(principal.id, "logout_all")
    response = Response(status_code=204)
    _clear_refresh_cookie(response)
    return response


@router.get("/auth/me", response_model=MeResponse)
def me(principal: Principal = Depends(get_current_principal)):
    user = get_user_by_id(principal.id) if principal.role != "service" else None
    if user is None:
        return MeResponse(id=principal.id, email=principal.email, role=principal.role)
    return MeResponse(id=user.id, email=user.email, role=user.role)


@router.get("/auth/me/usage", response_model=UsageResponse)
def my_usage(principal: Principal = Depends(get_current_principal)):
    """What the caller has spent on LLM calls today/this month against their budget."""
    return UsageResponse(**cost_budget.get_usage(principal.id))
