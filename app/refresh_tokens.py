"""Rotating refresh-token sessions.

Signing in produces two credentials:

- an ACCESS token (JWT, 15 minutes): sent on every request, stateless,
  revocable only through app.token_revocation;
- a REFRESH token (random 256-bit string, 14 days sliding / 30 days absolute):
  kept by the browser in an HttpOnly cookie that is only ever sent to /auth/*,
  and exchanged for a fresh pair when the access token expires.

Rotation with reuse detection. Every refresh invalidates the presented token
and issues its successor in the same *family* (the session). So a given token
is valid exactly once. If a token that was already rotated away is presented
again, two parties hold it - the user and whoever stole it - and we cannot tell
which is which, so the entire family is revoked and the user signs in again.
The one benign cause is a race (two tabs refreshing in the same instant), which
is why a replay within `refresh_reuse_grace_s` is just refused, not escalated.

Only a SHA-256 of each token is stored. The token is high-entropy random, so an
unsalted fast hash is sufficient (there is nothing to brute-force, unlike a
password) and lets us look a presented token up by an indexed equality match.
"""

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from prometheus_client import Counter
from sqlalchemy import delete, or_, select, update

from app import token_revocation
from app.config import settings
from app.db import get_session
from app.logging_config import get_logger
from app.models import RefreshToken, User

logger = get_logger(__name__)

REFRESH_EVENTS = Counter(
    "paperparser_refresh_token_events_total",
    "Refresh-token lifecycle events (issued, rotated, rejected for a reason, revoked)",
    ["event"],
)

# Reasons rotate() refuses, which the router maps to a response.
REASON_INVALID = "invalid"
REASON_REVOKED = "revoked"
REASON_EXPIRED = "expired"
REASON_REUSE_DETECTED = "reuse_detected"
REASON_REUSE_GRACE = "reuse_grace"
REASON_USER_INACTIVE = "user_inactive"

_PURGE_BATCH = 1000
_REVOKED_ROW_RETENTION = timedelta(days=7)
_EXPIRED_ROW_RETENTION = timedelta(days=1)


class RefreshError(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class IssuedRefreshToken:
    token: str  # plaintext - exists only here and in the browser's cookie
    family_id: str  # == the access token's `sid` claim
    expires_at: datetime


@dataclass(frozen=True)
class RotationResult:
    user: User
    issued: IssuedRefreshToken


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _new_token() -> str:
    return secrets.token_urlsafe(48)


def start_session(user_id: str) -> IssuedRefreshToken:
    """A successful login: a new family with its first refresh token."""
    now = _utcnow()
    family_id = str(uuid.uuid4())
    family_expires_at = now + timedelta(days=settings.refresh_token_family_max_days)
    expires_at = min(now + timedelta(days=settings.refresh_token_expire_days), family_expires_at)
    token = _new_token()
    with get_session() as session:
        session.add(
            RefreshToken(
                user_id=user_id,
                family_id=family_id,
                token_hash=hash_token(token),
                expires_at=expires_at,
                family_expires_at=family_expires_at,
            )
        )
    REFRESH_EVENTS.labels(event="issued").inc()
    # Housekeeping rides on logins (cheap, indexed) so no extra scheduler is needed.
    if secrets.randbelow(50) == 0:
        purge_dead_tokens()
    return IssuedRefreshToken(token=token, family_id=family_id, expires_at=expires_at)


def _revoke_family_rows(session, family_id: str, now: datetime, reason: str) -> None:
    session.execute(
        update(RefreshToken)
        .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=now, revoked_reason=reason)
    )


def rotate(token: str) -> RotationResult:
    """Exchanges a refresh token for its successor, or raises RefreshError.

    The presented row is locked (SELECT ... FOR UPDATE) so two simultaneous
    requests with the same token serialize: exactly one wins, the other sees
    `used_at` set. The decision is made inside one transaction and any
    consequence that must persist (revoking a family) is committed BEFORE the
    error is raised - raising inside the `with` would roll it back."""
    token_hash = hash_token(token)
    now = _utcnow()
    reason: str | None = None
    family_for_denylist: str | None = None
    result: RotationResult | None = None

    with get_session() as session:
        row = (
            session.query(RefreshToken)
            .filter(RefreshToken.token_hash == token_hash)
            .with_for_update()
            .one_or_none()
        )
        if row is None:
            reason = REASON_INVALID
        elif row.revoked_at is not None:
            reason = REASON_REVOKED
        elif row.expires_at <= now or row.family_expires_at <= now:
            reason = REASON_EXPIRED
        elif row.used_at is not None:
            if (now - row.used_at).total_seconds() <= settings.refresh_reuse_grace_s:
                reason = REASON_REUSE_GRACE
            else:
                _revoke_family_rows(session, row.family_id, now, REASON_REUSE_DETECTED)
                reason = REASON_REUSE_DETECTED
                family_for_denylist = row.family_id
        else:
            user = session.get(User, row.user_id)
            if user is None or not user.is_active:
                _revoke_family_rows(session, row.family_id, now, REASON_USER_INACTIVE)
                reason = REASON_USER_INACTIVE
                family_for_denylist = row.family_id
            else:
                new_token = _new_token()
                new_expires_at = min(now + timedelta(days=settings.refresh_token_expire_days), row.family_expires_at)
                row.used_at = now
                session.add(
                    RefreshToken(
                        user_id=row.user_id,
                        family_id=row.family_id,
                        token_hash=hash_token(new_token),
                        expires_at=new_expires_at,
                        family_expires_at=row.family_expires_at,
                    )
                )
                # Keep the family's table footprint bounded: rotated-away tokens
                # only need to stay recognisable (for replay detection) for a day.
                session.execute(
                    delete(RefreshToken).where(
                        RefreshToken.family_id == row.family_id,
                        RefreshToken.used_at.is_not(None),
                        RefreshToken.used_at < now - timedelta(seconds=settings.refresh_used_retention_s),
                    )
                )
                session.flush()
                session.expunge(user)
                result = RotationResult(
                    user=user,
                    issued=IssuedRefreshToken(token=new_token, family_id=row.family_id, expires_at=new_expires_at),
                )

    if result is not None:
        REFRESH_EVENTS.labels(event="rotated").inc()
        return result

    REFRESH_EVENTS.labels(event=reason).inc()
    if family_for_denylist is not None:
        # Outstanding access tokens of the compromised session die now, not in <=15 min.
        token_revocation.revoke_session(family_for_denylist)
        logger.warning(
            "refresh_token_session_revoked", extra={"family_id": family_for_denylist, "reason": reason}
        )
    raise RefreshError(reason)


def revoke_family(family_id: str, reason: str) -> None:
    """Ends one session (logout): refresh tokens and in-flight access tokens."""
    with get_session() as session:
        _revoke_family_rows(session, family_id, _utcnow(), reason)
    token_revocation.revoke_session(family_id)
    REFRESH_EVENTS.labels(event="revoked").inc()


def revoke_family_for_token(token: str) -> str | None:
    """Logout by cookie: finds the session the presented refresh token belongs
    to (even if that token was already rotated away) and ends it. Returns the
    family id, or None if the token is unknown."""
    with get_session() as session:
        family_id = session.execute(
            select(RefreshToken.family_id).where(RefreshToken.token_hash == hash_token(token))
        ).scalar_one_or_none()
    if family_id is not None:
        revoke_family(family_id, "logout")
    return family_id


def revoke_all_for_user(user_id: str, reason: str) -> None:
    """Ends every session of one user ("log out everywhere", a deactivated
    account, a role change that makes existing tokens' claims stale)."""
    with get_session() as session:
        session.execute(
            update(RefreshToken)
            .where(RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=_utcnow(), revoked_reason=reason)
        )
    token_revocation.revoke_user_tokens(user_id)
    REFRESH_EVENTS.labels(event="revoked_all").inc()
    logger.info("user_sessions_revoked", extra={"user_id": user_id, "reason": reason})


def purge_dead_tokens(batch: int = _PURGE_BATCH) -> int:
    """Deletes rows that can no longer matter: expired for a day, or revoked for
    a week. Bounded per call. Returns how many were removed."""
    now = _utcnow()
    dead = or_(
        RefreshToken.expires_at < now - _EXPIRED_ROW_RETENTION,
        RefreshToken.revoked_at < now - _REVOKED_ROW_RETENTION,
    )
    try:
        with get_session() as session:
            ids = select(RefreshToken.id).where(dead).limit(batch)
            return session.execute(delete(RefreshToken).where(RefreshToken.id.in_(ids))).rowcount or 0
    except Exception:
        # Housekeeping must never break a login.
        logger.exception("refresh_token_purge_failed")
        return 0
