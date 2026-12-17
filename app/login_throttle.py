"""Brute-force protection for POST /auth/login.

The per-identity rate limiter (app.rate_limit) only runs for callers that are
already authenticated, so before this module the login endpoint could be hit as
fast as bcrypt allowed. Failed sign-ins are now counted in a sliding-free
fixed window (LOGIN_FAILURE_WINDOW_S, default 15 min) under two keys:

- per ACCOUNT (the email, hashed): stops guessing one user's password from
  many addresses. Capped generously (10) so an attacker cannot lock a victim
  out with a handful of bad attempts for long - the window just expires.
- per client IP: stops one machine spraying many accounts (30).

The check runs BEFORE the password is verified, so a throttled client also
stops costing us bcrypt CPU. A success clears the account's counter.

Counters live in Redis when configured (shared by all replicas; INCR+EXPIRE in
one Lua script so a crash can never leave a key without a TTL) and fall back
to a per-process map when Redis is absent or unreachable.
"""

import hashlib
import threading
import time

from fastapi import HTTPException
from prometheus_client import Counter

from app import redis_client
from app.config import settings

LOGIN_THROTTLED = Counter("paperparser_login_throttled_total", "Sign-in attempts refused by the failure throttle", ["scope"])
LOGIN_FAILURES = Counter("paperparser_login_failures_total", "Failed sign-in attempts")

_INCR_WITH_TTL_LUA = """
local c = redis.call('INCR', KEYS[1])
if c == 1 then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
return c
"""

_local_lock = threading.Lock()
_local: dict[str, tuple[int, float]] = {}  # key -> (count, window_ends_at)
_LOCAL_MAX_KEYS = 50_000
_script = None
_script_client = None


def _email_key(email: str) -> str:
    digest = hashlib.sha256(email.strip().lower().encode("utf-8")).hexdigest()[:32]
    return f"email:{digest}"


def _ip_key(ip: str) -> str:
    return f"ip:{ip}"


def _limits(email: str, ip: str) -> list[tuple[str, str, int]]:
    return [
        ("account", _email_key(email), settings.login_max_failures_per_email),
        ("ip", _ip_key(ip), settings.login_max_failures_per_ip),
    ]


def _local_get(key: str) -> tuple[int, int]:
    """(count, seconds_left); (0, 0) when absent/expired."""
    with _local_lock:
        entry = _local.get(key)
        if entry is None:
            return 0, 0
        count, ends = entry
        left = ends - time.time()
        if left <= 0:
            del _local[key]
            return 0, 0
        return count, int(left) + 1


def _local_incr(key: str) -> None:
    with _local_lock:
        now = time.time()
        if len(_local) >= _LOCAL_MAX_KEYS:
            for stale in [k for k, (_, ends) in _local.items() if ends <= now]:
                del _local[stale]
        count, ends = _local.get(key, (0, 0.0))
        if ends <= now:
            count, ends = 0, now + settings.login_failure_window_s
        _local[key] = (count + 1, ends)


def _read(key: str) -> tuple[int, int]:
    if redis_client.is_configured():
        def run(client):
            pipe = client.pipeline()
            pipe.get(redis_client.key("login", key))
            pipe.ttl(redis_client.key("login", key))
            value, ttl = pipe.execute()
            return int(value or 0), max(int(ttl), 0)

        result = redis_client.redis_call("login_throttle", run)
        if result is not redis_client.UNAVAILABLE:
            return result
    return _local_get(key)


def _incr(key: str) -> None:
    if redis_client.is_configured():
        def run(client):
            global _script, _script_client
            if _script is None or _script_client is not client:
                _script = client.register_script(_INCR_WITH_TTL_LUA)
                _script_client = client
            return _script(keys=[redis_client.key("login", key)], args=[settings.login_failure_window_s])

        if redis_client.redis_call("login_throttle", run) is not redis_client.UNAVAILABLE:
            return
    _local_incr(key)


def check_allowed(email: str, ip: str) -> None:
    """Raises 429 (with Retry-After) if this account or IP is over its limit."""
    for scope, key, limit in _limits(email, ip):
        if limit <= 0:
            continue
        count, seconds_left = _read(key)
        if count >= limit:
            LOGIN_THROTTLED.labels(scope=scope).inc()
            retry_after = max(seconds_left, 1)
            raise HTTPException(
                status_code=429,
                detail=f"Too many failed sign-in attempts. Try again in {max(1, retry_after // 60)} minute(s).",
                headers={"Retry-After": str(retry_after)},
            )


def record_failure(email: str, ip: str) -> None:
    LOGIN_FAILURES.inc()
    for _scope, key, limit in _limits(email, ip):
        if limit > 0:
            _incr(key)


def record_success(email: str) -> None:
    """A correct password clears that account's counter (the IP's stays: one IP
    that also fails elsewhere should not be forgiven by one good login)."""
    key = _email_key(email)
    with _local_lock:
        _local.pop(key, None)
    if redis_client.is_configured():
        redis_client.redis_call("login_throttle", lambda c: c.delete(redis_client.key("login", key)))


def reset_for_tests() -> None:
    global _script, _script_client
    with _local_lock:
        _local.clear()
    _script = None
    _script_client = None
