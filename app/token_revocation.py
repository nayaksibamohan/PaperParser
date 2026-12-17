"""Revocation list for ACCESS tokens.

An access token is a stateless JWT: nothing in it can be "deleted". To end one
early (logout, "log out everywhere", a deactivated account, a refresh-token
replay) we remember the *session* or the *user* in a small, expiring denylist
and consult it on every authenticated request:

- `rv:sid:<session id>`   -> that one session (one login's family of tokens)
- `rv:user:<user id>`     -> every token of the user issued at or before the
                             stored millisecond timestamp (so a login AFTER a
                             "log out everywhere" works immediately)

Entries live only as long as an access token can (JWT_ACCESS_TOKEN_EXPIRE_MINUTES
+ a minute of slack), after which `exp` rejects the token on its own - so the
list never grows without bound. The authoritative record of sessions is the
refresh_tokens table in Postgres; this is just the fast path that lets a
revocation take effect on the 15-minute access tokens already in flight.

Storage: Redis (shared by every API replica) when configured, plus an
in-process copy that is always written and read. The in-process copy is what
makes revocation exact for a single replica and for Redis-less dev; Redis is
what makes it reach the other replicas.

Failure mode, chosen deliberately: if Redis is configured but cannot be asked,
the check FAILS OPEN (the token is accepted) and is counted in
`paperparser_revocation_check_unavailable_total`. The exposure is bounded by the
access-token lifetime, whereas failing closed would turn a Redis blip into a
site-wide logout. The refresh path (Postgres) is unaffected: a revoked session
cannot obtain a new access token either way.
"""

import threading
import time

from prometheus_client import Counter

from app import redis_client
from app.config import settings

REVOCATION_CHECK_UNAVAILABLE = Counter(
    "paperparser_revocation_check_unavailable_total",
    "Access-token revocation checks that could not reach Redis and let the token through",
)

_LOCAL_MAX_ENTRIES = 50_000


class _LocalDenylist:
    """key -> (expires_at epoch seconds, value). Tiny TTL map, purged lazily."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, tuple[float, float]] = {}

    def set(self, key: str, value: float, ttl_s: float) -> None:
        with self._lock:
            if len(self._items) >= _LOCAL_MAX_ENTRIES:
                self._purge_locked(time.time())
            self._items[key] = (time.time() + ttl_s, value)

    def get(self, key: str) -> float | None:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at <= time.time():
                del self._items[key]
                return None
            return value

    def _purge_locked(self, now: float) -> None:
        for key in [k for k, (exp, _) in self._items.items() if exp <= now]:
            del self._items[key]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


_local = _LocalDenylist()


def _ttl_s() -> int:
    return settings.jwt_access_token_expire_minutes * 60 + 60


def _now_ms() -> int:
    return int(time.time() * 1000)


def revoke_session(session_id: str) -> None:
    """Every access token carrying this `sid` stops working immediately."""
    ttl = _ttl_s()
    _local.set(f"sid:{session_id}", 1.0, ttl)
    redis_client.redis_call(
        "revocation", lambda c: c.set(redis_client.key("rv", "sid", session_id), "1", ex=ttl)
    )


def revoke_user_tokens(user_id: str) -> None:
    """Every access token issued to this user up to now stops working."""
    ttl = _ttl_s()
    cutoff_ms = float(_now_ms())
    _local.set(f"user:{user_id}", cutoff_ms, ttl)
    redis_client.redis_call(
        "revocation", lambda c: c.set(redis_client.key("rv", "user", user_id), str(cutoff_ms), ex=ttl)
    )


def is_revoked(session_id: str | None, user_id: str, issued_at_ms: int) -> bool:
    """`issued_at_ms` is the token's `iatm` claim; a token without one (minted
    before this feature existed) counts as 0, i.e. older than any cutoff."""
    if session_id and _local.get(f"sid:{session_id}") is not None:
        return True
    local_cutoff = _local.get(f"user:{user_id}")
    if local_cutoff is not None and issued_at_ms <= local_cutoff:
        return True

    if not redis_client.is_configured():
        return False

    keys = [redis_client.key("rv", "user", user_id)]
    if session_id:
        keys.append(redis_client.key("rv", "sid", session_id))
    values = redis_client.redis_call("revocation", lambda c: c.mget(keys))
    if values is redis_client.UNAVAILABLE:
        REVOCATION_CHECK_UNAVAILABLE.inc()
        return False
    user_cutoff = values[0]
    if user_cutoff is not None and issued_at_ms <= float(user_cutoff):
        return True
    return session_id is not None and len(values) > 1 and values[1] is not None


def reset_for_tests() -> None:
    _local.clear()
