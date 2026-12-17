"""The one place that talks to Redis: a lazily built shared client, a circuit
breaker, and a helper that turns "Redis is down" into a value instead of an
exception.

Why this exists: the API's cross-replica state (response cache, rate-limit
counters, feedback Q&A store) lives in Redis, and Redis is on the hot path of
EVERY request. Two rules follow, and both are enforced here rather than at
each call site:

1. Redis being slow or down must never fail a request. A cache miss is
   correct, and the rate limiter has a per-process fallback (see
   app.rate_limit), so callers pass a default and get it back on any error.
2. Redis being down must not make requests SLOW either. Without a breaker every
   request would wait out the socket timeout (twice: cache + rate limit)
   before falling back. After `redis_breaker_failures` consecutive failures
   the breaker opens and Redis is skipped entirely for
   `redis_breaker_cooldown_s`; the first call after the cooldown is a probe.

With `settings.redis_url` empty there is no client at all (`get_redis()` is
None) and every caller uses its in-process implementation - identical to the
pre-Redis behaviour, which is what a single replica and the unit tests want.
"""

import threading
import time
from typing import Callable, TypeVar

import redis
from prometheus_client import Counter, Gauge

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

T = TypeVar("T")

REDIS_ERRORS = Counter(
    "paperparser_redis_errors_total",
    "Redis calls that failed (and were answered with the caller's fallback instead)",
    ["component"],
)
REDIS_BREAKER_OPEN = Gauge(
    "paperparser_redis_breaker_open", "1 while this process is skipping Redis because of repeated failures"
)
REDIS_BREAKER_OPENED = Counter(
    "paperparser_redis_breaker_opened_total", "Times the Redis circuit breaker has opened in this process"
)

# Returned by redis_call() when Redis is unconfigured, the breaker is open, or
# the call failed - distinct from None so a caller can tell "no value stored"
# from "could not ask". Compare with `is UNAVAILABLE`.
UNAVAILABLE = object()

# What counts as "Redis did not answer". RedisError covers timeouts,
# connection loss, a script error and READONLY/LOADING replies; OSError the
# raw socket failures that can escape the client.
_REDIS_FAILURES = (redis.RedisError, OSError)


class _Breaker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._open_until = 0.0

    def allow(self) -> bool:
        return time.monotonic() >= self._open_until

    def record_success(self) -> None:
        with self._lock:
            was_open = self._open_until > 0.0
            self._consecutive_failures = 0
            self._open_until = 0.0
        if was_open:
            REDIS_BREAKER_OPEN.set(0)
            logger.info("redis_breaker_closed")

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            tripped = self._consecutive_failures >= max(1, settings.redis_breaker_failures)
            if tripped:
                already_open = self._open_until > time.monotonic()
                self._open_until = time.monotonic() + settings.redis_breaker_cooldown_s
                # Keep counting failures so a failed probe re-opens at once.
        if tripped and not already_open:
            REDIS_BREAKER_OPEN.set(1)
            REDIS_BREAKER_OPENED.inc()
            logger.error(
                "redis_breaker_opened",
                extra={"cooldown_s": settings.redis_breaker_cooldown_s, "failures": settings.redis_breaker_failures},
            )

    def reset(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._open_until = 0.0
        REDIS_BREAKER_OPEN.set(0)


_breaker = _Breaker()
_client_lock = threading.Lock()
_client: "redis.Redis | None" = None
_client_url: str | None = None


def _build_client(url: str) -> "redis.Redis":
    """Separate from get_redis() so tests can substitute a fakeredis client."""
    return redis.Redis.from_url(
        url,
        decode_responses=True,
        socket_timeout=settings.redis_socket_timeout_s,
        socket_connect_timeout=settings.redis_socket_timeout_s,
        max_connections=settings.redis_max_connections,
        health_check_interval=30,
    )


def get_redis() -> "redis.Redis | None":
    """The shared client, or None when Redis is not configured or the breaker
    is open. redis-py clients are thread-safe and pool their connections, so
    one instance serves every request thread."""
    global _client, _client_url
    url = settings.redis_url
    if not url:
        return None
    if not _breaker.allow():
        return None
    if _client is None or _client_url != url:
        with _client_lock:
            if _client is None or _client_url != url:
                _client = _build_client(url)
                _client_url = url
    return _client


def redis_call(component: str, fn: Callable[["redis.Redis"], T], default=UNAVAILABLE):
    """Runs fn(client) and returns its result, or `default` if Redis is not
    configured / the breaker is open / the call raised. `component` labels the
    error metric ("cache", "rate_limit", ...)."""
    client = get_redis()
    if client is None:
        return default
    try:
        result = fn(client)
    except _REDIS_FAILURES as exc:
        REDIS_ERRORS.labels(component=component).inc()
        _breaker.record_failure()
        logger.warning("redis_call_failed", extra={"component": component, "error": repr(exc)})
        return default
    _breaker.record_success()
    return result


def is_configured() -> bool:
    """Whether a Redis URL is set at all (independent of the breaker state).
    Callers use this to pick their implementation: unconfigured = in-process,
    configured = Redis with an in-process fallback while it is unreachable."""
    return bool(settings.redis_url)


def key(*parts: str) -> str:
    """Namespaced key: '<prefix>:<part>:<part>...'."""
    return ":".join([settings.redis_key_prefix, *parts])


def ping() -> bool | None:
    """True/False = Redis answered/did not; None = Redis is not configured."""
    if not settings.redis_url:
        return None
    return redis_call("ping", lambda c: bool(c.ping()), default=False)


def reset_for_tests() -> None:
    global _client, _client_url
    with _client_lock:
        _client = None
        _client_url = None
    _breaker.reset()
