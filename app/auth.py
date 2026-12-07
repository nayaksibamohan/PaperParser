"""JWT-based authentication for the UI (login, current-principal
resolution) and the admin-role gate.

This sits alongside, not on top of, the older static-X-API-Key mechanism
(app.config.settings.api_key) so existing service/script callers (e.g.
test-query.py) keep working unmodified - see get_current_principal for the
precedence between the two.

Crucially, get_current_principal's return value is what app.cache's cache
key gets namespaced by (see api.py's make_cache_key calls) - closing the
identity-leak risk app.cache's own module docstring warned about ("if auth/
multi-tenancy is added later, the cache key MUST incorporate the user/
tenant identity, or one user's cached answer could be served to another").
"""
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import Depends, Header, HTTPException, Query

from app.config import settings
from app.logging_config import get_logger
from app.rate_limit import check_rate_limit, key_id_for

logger = get_logger(__name__)

JWT_ALGORITHM = "HS256"
# bcrypt's algorithm caps input at 72 bytes; passwords are truncated (not
# rejected) beyond that, since refusing a long-but-otherwise-fine password
# outright would be a worse user experience than this practically-invisible
# limit (72 bytes is well beyond any password a human types).
_BCRYPT_MAX_PASSWORD_BYTES = 72

# Falls back to a random per-process secret when JWT_SECRET_KEY isn't
# configured, rather than signing with an empty/predictable key - tokens
# just won't survive a restart or be valid across multiple replicas until a
# real secret is set (see .env.example).
if settings.jwt_secret_key:
    _JWT_SECRET_KEY = settings.jwt_secret_key
else:
    _JWT_SECRET_KEY = secrets.token_hex(32)
    logger.warning("jwt_secret_key_not_configured_using_ephemeral_key")


@dataclass(frozen=True)
class Principal:
    id: str
    email: str
    role: str  # "user" | "admin" | "service"


ANONYMOUS_PRINCIPAL = Principal(id="anonymous", email="", role="user")


def hash_password(password: str) -> str:
    truncated = password.encode("utf-8")[:_BCRYPT_MAX_PASSWORD_BYTES]
    return bcrypt.hashpw(truncated, bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    truncated = password.encode("utf-8")[:_BCRYPT_MAX_PASSWORD_BYTES]
    return bcrypt.checkpw(truncated, password_hash.encode("utf-8"))


def create_access_token(user) -> str:
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_access_token_expire_minutes)
    payload = {"sub": user.id, "email": user.email, "role": user.role, "exp": expires_at}
    return jwt.encode(payload, _JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def _decode_token(token: str) -> Principal | None:
    try:
        payload = jwt.decode(token, _JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError:
        return None
    return Principal(id=payload["sub"], email=payload.get("email", ""), role=payload.get("role", "user"))


def get_current_principal(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    token: str | None = Query(default=None),
) -> Principal:
    """Resolves the caller's identity for every query-serving endpoint.
    Checked in order:

    1. A valid `Authorization: Bearer <jwt>` - a real logged-in UI user.
    2. A valid `X-API-Key` matching settings.api_key - a service/script
       caller, given a stable synthetic identity (derived from a hash of the
       key, never the raw key) so its cache entries and rate-limit budget
       are still namespaced, not tied to an individual human.
    3. Neither, but settings.api_key is unset - the pre-existing "leave
       PAPERPARSER_API_KEY blank to disable auth (dev only)" escape hatch,
       preserved as-is: the caller is treated as a single shared anonymous
       principal, matching pre-auth behavior exactly.

    Otherwise: 401. Every successful branch also enforces the per-identity
    rate limit (app.rate_limit.check_rate_limit), same as the old
    require_api_key did.

    The `?token=` query parameter is a same-power equivalent to the
    Authorization header, used only because the browser EventSource API
    (the live document-processing-stage stream) has no way to set custom
    request headers - a URL query parameter is the standard workaround for
    SSE auth. It's available on every route using this dependency, not just
    the SSE one, to avoid a second, divergent identity-resolution path; the
    trade-off is that a caller choosing this option puts their token
    somewhere more likely to be logged (server access logs, browser
    history) than a header would be - a real but narrow exposure, not a way
    to bypass authentication.

    # `token` is only ever a real str (from FastAPI) or None (the
    # parameter's own default) when this runs as an actual request
    # dependency - guarded with isinstance because several tests (matching
    # this codebase's existing convention - see app.rate_limit's
    # # check_rate_limit callers) call this function directly without going
    # through FastAPI's dependency injection, in which case an *unsupplied*
    # `token` argument would otherwise bind to Query(default=None)'s own
    # # marker object rather than None.
    """
    token = token if isinstance(token, str) else None
    authorization = authorization or (f"Bearer {token}" if token else None)
    if authorization and authorization.lower().startswith("bearer "):
        principal = _decode_token(authorization[len("bearer "):].strip())
        if principal is None:
            raise HTTPException(status_code=401, detail="Invalid or expired token")
        if not check_rate_limit(principal.id):
            raise HTTPException(status_code=429, detail="Rate limit exceeded, try again later")
        return principal

    if settings.api_key:
        if x_api_key != settings.api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing credentials")
        principal = Principal(id=f"service:{key_id_for(x_api_key)}", email="", role="service")
        if not check_rate_limit(principal.id):
            raise HTTPException(status_code=429, detail="Rate limit exceeded, try again later")
        return principal

    if not check_rate_limit(ANONYMOUS_PRINCIPAL.id):
        raise HTTPException(status_code=429, detail="Rate limit exceeded, try again later")
    return ANONYMOUS_PRINCIPAL


def require_admin(principal: Principal = Depends(get_current_principal)) -> Principal:
    if principal.role != "admin":
        raise HTTPException(status_code=403, detail="Admin privileges required")
    return principal
