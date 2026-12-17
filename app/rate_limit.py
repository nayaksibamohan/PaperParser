"""Per-API-key request rate limiting: every caller gets an enforced usage budget,
so one key can't monopolize the API or run up unbounded LLM cost.

With Redis (settings.redis_url) the budget is enforced across ALL API
replicas: a sliding-window counter evaluated by one atomic Lua script. Without
Redis - or while Redis is unreachable - each process counts for itself with a
fixed window, so the effective limit is `limit x replicas` instead of `limit`:
degraded, but never open (see check_rate_limit).

Why a sliding-window counter instead of the old fixed window: a fixed window
resets at a boundary, so a caller can send `limit` requests just before it and
`limit` more just after - twice the budget in a second. The sliding-window
counter weighs the previous window by how much of it still overlaps the last
`window` seconds (estimated = prev * (1 - elapsed_fraction) + current), which
removes that burst at the cost of two counters per key - and, unlike a
sorted-set sliding LOG, memory stays constant per key however large the limit.

Why a Lua script: "read two counters, decide, INCR" as separate commands lets
two replicas both read 59 and both admit the 60th request. Redis runs a script
atomically, so the decision and the increment cannot interleave. The script
reads the time from Redis (TIME) instead of trusting each replica's clock, so
replicas with skewed clocks still agree on which window a request falls in.
"""
import hashlib
import math
import threading
import time

from prometheus_client import Counter

from app import redis_client
from app.cache import LRUTTLCache
from app.config import settings

RATE_LIMIT_EXCEEDED = Counter(
    "paperparser_rate_limit_exceeded_total", "Requests rejected for exceeding the per-key rate limit", ["key_id"]
)

API_REQUESTS_BY_KEY = Counter(
    "paperparser_api_requests_total", "API requests seen, labeled by a truncated hash of the caller's API key", ["key_id"]
)

RATE_LIMIT_FALLBACK = Counter(
    "paperparser_rate_limit_local_fallback_total",
    "Requests rate-limited by the per-process fallback because Redis could not be asked",
)

_WINDOW_SECONDS = 60
# The per-process fallback counter (also the whole limiter when Redis is not
# configured). Fixed window, as before.
_window_store = LRUTTLCache(max_size=10_000, ttl_seconds=_WINDOW_SECONDS)
# LRUTTLCache.get/set are individually locked, but "read, add one, write back"
# is not atomic - and with the endpoints running on a large thread pool two
# threads can lose an increment. Serialise the read-modify-write.
_local_lock = threading.Lock()

# KEYS[1] = "<prefix>:rl:<key_id>"; ARGV = limit, window seconds.
# Returns {allowed (1/0), estimated requests in the sliding window}.
# A rejected request is NOT counted, so a client hammering a closed door does
# not extend its own lockout.
_SLIDING_WINDOW_LUA = """
local limit = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local idx = math.floor(now / window)
local frac = (now - idx * window) / window
local cur_key = KEYS[1] .. ':' .. idx
local prev_key = KEYS[1] .. ':' .. (idx - 1)
local cur = tonumber(redis.call('GET', cur_key) or '0')
local prev = tonumber(redis.call('GET', prev_key) or '0')
local estimated = prev * (1 - frac) + cur
if estimated + 1 > limit then
  return {0, math.ceil(estimated)}
end
cur = redis.call('INCR', cur_key)
if cur == 1 then
  redis.call('EXPIRE', cur_key, window * 2)
end
return {1, math.ceil(prev * (1 - frac) + cur)}
"""

_script_lock = threading.Lock()
_script = None
_script_client = None


def key_id_for(api_key: str | None) -> str:
    """A short, non-reversible identifier for metrics labels - never the raw
    key itself, so API keys don't end up readable in Prometheus/logs."""
    if not api_key:
        return "anonymous"
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


def _registered_script(client):
    """register_script() once per client: redis-py then calls it by SHA
    (EVALSHA) and transparently re-loads it if the server restarted."""
    global _script, _script_client
    if _script is None or _script_client is not client:
        with _script_lock:
            if _script is None or _script_client is not client:
                _script = client.register_script(_SLIDING_WINDOW_LUA)
                _script_client = client
    return _script


def _check_redis(key_id: str, limit: int):
    """True/False from the shared limiter, or redis_client.UNAVAILABLE."""

    def run(client):
        script = _registered_script(client)
        allowed, _estimated = script(keys=[redis_client.key("rl", key_id)], args=[limit, _WINDOW_SECONDS])
        return int(allowed) == 1

    return redis_client.redis_call("rate_limit", run)


def _check_local(key_id: str, limit: int) -> bool:
    window = math.floor(time.time() / _WINDOW_SECONDS)
    window_key = f"{key_id}:{window}"
    with _local_lock:
        count = (_window_store.get(window_key) or 0) + 1
        _window_store.set(window_key, count)
    return count <= limit


def check_rate_limit(api_key: str | None) -> bool:
    """Returns True if the request is allowed, False if the caller has
    exceeded settings.api_rate_limit_per_minute. A limit of 0 disables rate
    limiting entirely.

    Redis unreachable => fall back to counting in this process rather than
    letting everything through: a Redis outage must not also remove the one
    guard standing between a client and the LLM bill. The cost is that each
    replica enforces the full limit on its own, so the fleet-wide ceiling is
    `limit x replicas` until Redis is back (counted in
    paperparser_rate_limit_local_fallback_total)."""
    limit = settings.api_rate_limit_per_minute
    key_id = key_id_for(api_key)
    API_REQUESTS_BY_KEY.labels(key_id=key_id).inc()

    if limit <= 0:
        return True

    allowed = redis_client.UNAVAILABLE
    if redis_client.is_configured():
        allowed = _check_redis(key_id, limit)
        if allowed is redis_client.UNAVAILABLE:
            RATE_LIMIT_FALLBACK.inc()
    if allowed is redis_client.UNAVAILABLE:
        allowed = _check_local(key_id, limit)

    if not allowed:
        RATE_LIMIT_EXCEEDED.labels(key_id=key_id).inc()
        return False
    return True
