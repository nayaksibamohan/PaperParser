"""In-memory exact-match response cache for /search and /ask, to cut latency
and LLM spend on repeated questions. Deliberately a plain process-local
OrderedDict with TTL expiry + LRU eviction - no new dependency, and no
Redis - since correctness of a first pass matters more than surviving
process restarts or being shared across replicas. Swap the internals of
LRUTTLCache for a Redis-backed implementation later if the API ever runs as
multiple replicas or needs to survive restarts; callers (get_cached/
set_cached/make_cache_key) would not need to change shape.

Caching risk note: caching is only safe when the
cached value can't leak across users. Now that auth exists (app.auth), every
cache key built in api.py includes the caller's principal id
(user_id=principal.id) precisely to satisfy this - make_cache_key itself
has no opinion on what fields it's given, so this is an invariant callers
must uphold, not something enforced here. Any new cached endpoint MUST
include the caller's identity among its make_cache_key kwargs, or it
reintroduces the exact cross-user leak this note used to warn was only
theoretical.
"""
import hashlib
import json
import os
import time
from collections import OrderedDict
from threading import Lock

from prometheus_client import Counter

CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL_SECONDS", "3600"))
CACHE_MAX_SIZE = int(os.environ.get("CACHE_MAX_SIZE", "500"))

CACHE_HITS = Counter("paperparser_cache_hits_total", "Exact-match response cache hits")
CACHE_MISSES = Counter("paperparser_cache_misses_total", "Exact-match response cache misses")


class LRUTTLCache:
    """Hand-rolled LRU cache with optional per-entry TTL. Not built on
    functools.lru_cache because that memoizes a specific function's call
    arguments; here the key is constructed externally (see make_cache_key)
    and entries need to expire on their own schedule, not just get evicted
    on size pressure.
    """

    def __init__(self, max_size: int, ttl_seconds: float | None = None):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.store: OrderedDict[str, tuple[float | None, object]] = OrderedDict()
        self.lock = Lock()

    def get(self, key: str):
        with self.lock:
            entry = self.store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at is not None and time.monotonic() >= expires_at:
                del self.store[key]
                return None
            self.store.move_to_end(key)
            return value

    def set(self, key: str, value) -> None:
        with self.lock:
            expires_at = None if self.ttl_seconds is None else time.monotonic() + self.ttl_seconds
            self.store[key] = (expires_at, value)
            self.store.move_to_end(key)
            while len(self.store) > self.max_size:
                self.store.popitem(last=False)

    def __len__(self) -> int:
        with self.lock:
            return len(self.store)


_response_cache = LRUTTLCache(max_size=CACHE_MAX_SIZE, ttl_seconds=CACHE_TTL_SECONDS)


def make_cache_key(**kwargs) -> str:
    """Stable hash of arbitrary keyword fields (e.g. normalized question
    text, sorted filenames, top_k). Sorting keys and using a canonical JSON
    encoding makes the hash independent of argument order.
    """
    normalized = json.dumps(kwargs, sort_keys=True, default=str)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def get_cached(key: str) -> dict | None:
    value = _response_cache.get(key)
    if value is None:
        CACHE_MISSES.inc()
        return None
    CACHE_HITS.inc()
    return value


def set_cached(key: str, value: dict) -> None:
    """Stores `value` (the full response payload) alongside the time it was
    cached, under `_response_cache`'s own TTL/LRU policy.
    """
    _response_cache.set(key, {"response": value, "cached_at": time.time()})
