"""Per-API-key request rate limiting: every caller gets an enforced usage budget,
so one key can't monopolize the API or run up unbounded LLM cost.

Fixed-window counter, keyed by API key (or "anonymous" when no
PAPERPARSER_API_KEY auth is configured), reusing app.cache's LRUTTLCache so
a window's count naturally expires instead of needing a separate cleanup
task. This is intentionally simple (not a token bucket / sliding window) -
correct enough to give every key a real, enforced budget without adding a
new dependency.
"""
import hashlib
import math
import time

from prometheus_client import Counter

from app.cache import LRUTTLCache
from app.config import settings

RATE_LIMIT_EXCEEDED = Counter(
    "paperparser_rate_limit_exceeded_total", "Requests rejected for exceeding the per-key rate limit", ["key_id"]
)

API_REQUESTS_BY_KEY = Counter(
    "paperparser_api_requests_total", "API requests seen, labeled by a truncated hash of the caller's API key", ["key_id"]
)

_WINDOW_SECONDS = 60
_window_store = LRUTTLCache(max_size=10_000, ttl_seconds=_WINDOW_SECONDS)


def key_id_for(api_key: str | None) -> str:
    """A short, non-reversible identifier for metrics labels - never the raw
    key itself, so API keys don't end up readable in Prometheus/logs."""
    if not api_key:
        return "anonymous"
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


def check_rate_limit(api_key: str | None) -> bool:
    """Returns True if the request is allowed, False if the caller has
    exceeded settings.api_rate_limit_per_minute for the current window.
    A limit of 0 disables rate limiting entirely."""
    limit = settings.api_rate_limit_per_minute
    key_id = key_id_for(api_key)
    API_REQUESTS_BY_KEY.labels(key_id=key_id).inc()

    if limit <= 0:
        return True

    window = math.floor(time.time() / _WINDOW_SECONDS)
    window_key = f"{key_id}:{window}"
    count = (_window_store.get(window_key) or 0) + 1
    _window_store.set(window_key, count)

    if count > limit:
        RATE_LIMIT_EXCEEDED.labels(key_id=key_id).inc()
        return False
    return True
