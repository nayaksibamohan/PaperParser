"""Exact-match response cache for /search and /ask, to cut latency and LLM
spend on repeated questions - shared across API replicas through Redis when
`settings.redis_url` is set, process-local otherwise.

Two tiers of implementation behind one interface (get_cached / set_cached /
make_cache_key / clear_response_cache - callers never see which is active):

- LRUTTLCache: a hand-rolled in-process LRU with TTL expiry. It is the whole
  cache with no Redis (one replica, unit tests) and the degraded-mode fallback
  when Redis is configured but unreachable - so an outage costs cache sharing,
  not the cache.
- SharedTTLStore: the same get/set over Redis (JSON values, SETEX), so every
  replica sees every other replica's entries. Hit rate no longer divides by the
  replica count, and a restart no longer empties the cache.

Invalidation across replicas: entries are keyed by an "epoch" counter kept in
Redis. clear_response_cache() INCRs it, which makes every previous entry
unreachable at once on ALL replicas (O(1), no SCAN/DEL); the orphaned entries
simply expire by TTL. This replaces "each replica clears its own dict when it
notices the index changed", which with a shared cache would let a replica that
had not noticed yet write stale answers back after another replica cleared.
Each process memoises the epoch for settings.cache_epoch_ttl_s (1 s), which
bounds how long a replica can serve answers from the previous index after
another one noticed the switch - the same order of staleness the index
resolution cache (app.index_registry) already has.

Caching risk note: caching is only safe when the cached value can't leak
across users. Every cache key built in app.routers.query includes the
caller's principal id (user_id=principal.id) and the Document Group's
content_version - make_cache_key itself has no opinion on what fields it's
given, so this is an invariant callers must uphold, not something enforced
here. Any new cached endpoint MUST include the caller's identity among its
make_cache_key kwargs. Moving the cache into a shared store makes this MORE
important, not less: a missing user_id used to leak within one process, now it
would leak across the fleet.
"""
import hashlib
import json
import os
import time
from collections import OrderedDict
from threading import Lock

from prometheus_client import Counter

from app import redis_client
from app.config import settings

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

    def clear(self) -> None:
        with self.lock:
            self.store.clear()

    def __len__(self) -> int:
        with self.lock:
            return len(self.store)


class SharedTTLStore:
    """get/set of JSON-serialisable values with a TTL, shared across replicas
    when Redis is configured.

    `local` is the in-process LRUTTLCache. With no Redis it is the whole store.
    With Redis it is only the fallback: written to (and read from) while Redis
    is unreachable, so an outage degrades to the old per-process behaviour
    instead of losing the store. While Redis is healthy nothing is written
    locally, so values are not held twice.

    `versioned=True` namespaces keys under the shared epoch (see module
    docstring) so clear() can invalidate every replica's entries at once.
    """

    def __init__(self, namespace: str, local: LRUTTLCache, ttl_seconds: int, *, versioned: bool = False):
        self.namespace = namespace
        self.local = local
        self.ttl_seconds = max(1, int(ttl_seconds))
        self.versioned = versioned
        self._epoch_lock = Lock()
        self._epoch: str | None = None
        self._epoch_checked_at = 0.0

    # -- epoch -------------------------------------------------------------
    def _epoch_key(self) -> str:
        return redis_client.key(self.namespace, "epoch")

    def _current_epoch(self) -> str | None:
        """The shared epoch, or None when Redis can't be asked. Memoised."""
        now = time.monotonic()
        with self._epoch_lock:
            if self._epoch is not None and now - self._epoch_checked_at < settings.cache_epoch_ttl_s:
                return self._epoch
        value = redis_client.redis_call(self.namespace, lambda c: c.get(self._epoch_key()))
        if value is redis_client.UNAVAILABLE:
            return None
        epoch = value or "0"
        with self._epoch_lock:
            self._epoch = epoch
            self._epoch_checked_at = now
        return epoch

    def _redis_key(self, key: str) -> str | None:
        if not self.versioned:
            return redis_client.key(self.namespace, key)
        epoch = self._current_epoch()
        if epoch is None:
            return None
        return redis_client.key(self.namespace, epoch, key)

    # -- store -------------------------------------------------------------
    def get(self, key: str):
        if not redis_client.is_configured():
            return self.local.get(key)
        rkey = self._redis_key(key)
        if rkey is not None:
            raw = redis_client.redis_call(self.namespace, lambda c: c.get(rkey))
            if raw is not redis_client.UNAVAILABLE:
                if raw is None:
                    return None
                try:
                    return json.loads(raw)
                except ValueError:
                    return None  # a corrupt entry is just a miss
        # Redis configured but not answering: serve whatever this process kept.
        return self.local.get(key)

    def set(self, key: str, value) -> None:
        if not redis_client.is_configured():
            self.local.set(key, value)
            return
        rkey = self._redis_key(key)
        if rkey is not None:
            payload = json.dumps(value, default=str)
            ttl = self.ttl_seconds
            result = redis_client.redis_call(self.namespace, lambda c: c.set(rkey, payload, ex=ttl))
            if result is not redis_client.UNAVAILABLE:
                return
        self.local.set(key, value)

    def clear(self) -> None:
        """Invalidates every entry on every replica (versioned stores bump the
        shared epoch) and empties this process's local tier."""
        if self.versioned and redis_client.is_configured():
            new_epoch = redis_client.redis_call(self.namespace, lambda c: c.incr(self._epoch_key()))
            if new_epoch is not redis_client.UNAVAILABLE:
                with self._epoch_lock:
                    self._epoch = str(new_epoch)
                    self._epoch_checked_at = time.monotonic()
        self.local.clear()


# The process-local tier. Kept under this name because tests (and
# tests/vector_helpers.py) reach into it directly to reset state.
_response_cache = LRUTTLCache(max_size=CACHE_MAX_SIZE, ttl_seconds=CACHE_TTL_SECONDS)
_response_store = SharedTTLStore("cache", _response_cache, CACHE_TTL_SECONDS, versioned=True)


def make_cache_key(**kwargs) -> str:
    """Stable hash of arbitrary keyword fields (e.g. normalized question
    text, sorted filenames, top_k). Sorting keys and using a canonical JSON
    encoding makes the hash independent of argument order.
    """
    normalized = json.dumps(kwargs, sort_keys=True, default=str)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def get_cached(key: str) -> dict | None:
    value = _response_store.get(key)
    if value is None:
        CACHE_MISSES.inc()
        return None
    CACHE_HITS.inc()
    return value


def set_cached(key: str, value: dict) -> None:
    """Stores `value` (the full response payload) alongside the time it was
    cached, under the store's own TTL (and, in-process, LRU) policy.
    """
    _response_store.set(key, {"response": value, "cached_at": time.time()})


def clear_response_cache() -> None:
    """Drops every cached response. Called when this process notices the live
    vector index has changed (app.index_registry): answers computed against
    the previous index stay valid, but they should not outlive a deliberate
    switch. With Redis this invalidates the shared cache for ALL replicas in
    one step (see the epoch note in the module docstring); without it, only
    this process's cache - other processes clear theirs when they notice the
    same change (within settings.index_resolution_ttl_s of their next query
    that reaches retrieval)."""
    _response_store.clear()
