import time

from app.cache import LRUTTLCache, get_cached, make_cache_key, set_cached


def test_make_cache_key_is_stable_regardless_of_kwarg_order():
    key1 = make_cache_key(question="what is x", filenames=["a.pdf"], top_k=5)
    key2 = make_cache_key(top_k=5, filenames=["a.pdf"], question="what is x")
    assert key1 == key2


def test_make_cache_key_differs_for_different_inputs():
    key1 = make_cache_key(question="what is x", filenames=[], top_k=5)
    key2 = make_cache_key(question="what is y", filenames=[], top_k=5)
    assert key1 != key2


def test_make_cache_key_differs_by_user_id():
    """Identity-leak fix: api.py includes the caller's principal id in every
    cache key it builds (see app.cache's module docstring). Two different
    callers asking the identical question must get different keys, or one
    user's cached answer could be served to another."""
    key_a = make_cache_key(endpoint="ask", user_id="user-a", question="what is x")
    key_b = make_cache_key(endpoint="ask", user_id="user-b", question="what is x")
    assert key_a != key_b


def test_cache_entry_for_one_user_is_not_returned_for_another():
    key_a = make_cache_key(endpoint="ask", user_id="user-a", question="what is x")
    key_b = make_cache_key(endpoint="ask", user_id="user-b", question="what is x")
    set_cached(key_a, {"answer": "Only for user-a"})
    assert get_cached(key_b) is None


def test_get_cached_returns_none_for_unknown_key():
    assert get_cached("no-such-key-xyz") is None


def test_set_then_get_cached_round_trips_and_stores_timestamp():
    key = make_cache_key(question="round trip test", filenames=[], top_k=3)
    set_cached(key, {"answer": "42"})
    cached = get_cached(key)
    assert cached is not None
    assert cached["response"] == {"answer": "42"}
    assert isinstance(cached["cached_at"], float)


def test_lru_ttl_cache_basic_get_set():
    cache = LRUTTLCache(max_size=10, ttl_seconds=None)
    assert cache.get("a") is None
    cache.set("a", {"v": 1})
    assert cache.get("a") == {"v": 1}


def test_lru_ttl_cache_evicts_least_recently_used_when_full():
    cache = LRUTTLCache(max_size=2, ttl_seconds=None)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)  # should evict "a" (least recently used)
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    assert len(cache) == 2


def test_lru_ttl_cache_get_refreshes_recency():
    cache = LRUTTLCache(max_size=2, ttl_seconds=None)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.get("a")  # "a" is now most recently-used
    cache.set("c", 3)  # should evict "b", not "a"
    assert cache.get("a") == 1
    assert cache.get("b") is None
    assert cache.get("c") == 3


def test_lru_ttl_cache_entry_expires_after_ttl():
    cache = LRUTTLCache(max_size=10, ttl_seconds=0.05)
    cache.set("a", "value")
    assert cache.get("a") == "value"
    time.sleep(0.15)
    assert cache.get("a") is None


def test_lru_ttl_cache_with_no_ttl_never_expires():
    cache = LRUTTLCache(max_size=10, ttl_seconds=None)
    cache.set("a", "value")
    time.sleep(0.05)
    assert cache.get("a") == "value"


def test_lru_ttl_cache_len_reflects_current_size():
    cache = LRUTTLCache(max_size=5, ttl_seconds=None)
    assert len(cache) == 0
    cache.set("a", 1)
    cache.set("b", 2)
    assert len(cache) == 2
