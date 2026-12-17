"""Cross-replica state in Redis: the response cache, the feedback Q&A store and
the rate limiter - and what happens when Redis goes away.

Runs against fakeredis (pip install -r requirements-dev.txt; [lua] extra for the
rate limiter's script), no Docker needed. "Two replicas" is modelled as two
store objects with separate in-process tiers over ONE shared fake Redis server,
which is exactly the relationship two API containers have.
"""

import dataclasses
import threading

import fakeredis
import pytest
import redis

from app import cache, rate_limit, redis_client


@pytest.fixture
def shared_redis(monkeypatch):
    """Points the app at one in-memory Redis and returns a raw client to it."""
    server = fakeredis.FakeServer()

    def build(url):
        return fakeredis.FakeRedis(server=server, decode_responses=True)

    patched = dataclasses.replace(
        redis_client.settings,
        redis_url="redis://fake:6379/0",
        redis_breaker_failures=3,
        redis_breaker_cooldown_s=60.0,
        cache_epoch_ttl_s=0.0,  # no epoch memo: every replica sees a clear at once
    )
    monkeypatch.setattr(redis_client, "settings", patched)
    monkeypatch.setattr(cache, "settings", patched)
    monkeypatch.setattr(rate_limit, "settings", dataclasses.replace(patched, api_rate_limit_per_minute=5))
    monkeypatch.setattr(redis_client, "_build_client", build)
    redis_client.reset_for_tests()
    rate_limit._script = None
    rate_limit._script_client = None
    cache._response_cache.clear()
    rate_limit._window_store.clear()
    yield fakeredis.FakeRedis(server=server, decode_responses=True)
    redis_client.reset_for_tests()


def _replica(namespace="cache", versioned=True):
    """A second 'API container': its own in-process tier, the same Redis."""
    return cache.SharedTTLStore(
        namespace, cache.LRUTTLCache(max_size=100, ttl_seconds=60), 60, versioned=versioned
    )


# --------------------------------------------------------------------------- #
# Response cache
# --------------------------------------------------------------------------- #


def test_entry_written_by_one_replica_is_a_hit_on_another(shared_redis):
    replica_a, replica_b = _replica(), _replica()
    replica_a.set("k", {"answer": "42"})
    assert replica_b.get("k") == {"answer": "42"}
    # ...and was not duplicated into either process's own memory.
    assert len(replica_a.local) == 0 and len(replica_b.local) == 0


def test_clear_on_one_replica_invalidates_every_replica(shared_redis):
    replica_a, replica_b = _replica(), _replica()
    replica_a.set("k", {"answer": "old index"})
    assert replica_b.get("k") is not None

    replica_a.clear()  # what clear_response_cache() does when the live index switches

    assert replica_b.get("k") is None
    assert replica_a.get("k") is None
    # New writes land in the new epoch and are shared again.
    replica_b.set("k", {"answer": "new index"})
    assert replica_a.get("k") == {"answer": "new index"}


def test_entries_expire_via_redis_ttl(shared_redis):
    replica = _replica()
    replica.set("k", {"v": 1})
    keys = shared_redis.keys("pp:cache:*:k")
    assert len(keys) == 1
    assert 0 < shared_redis.ttl(keys[0]) <= 60


def test_public_cache_functions_use_the_shared_store(shared_redis):
    key = cache.make_cache_key(endpoint="ask", user_id="u1", question="what is x")
    cache.set_cached(key, {"answer": "from redis"})
    # Wipe this process's memory; a different replica would not have it either.
    cache._response_cache.clear()
    cached = cache.get_cached(key)
    assert cached is not None and cached["response"] == {"answer": "from redis"}


def test_a_corrupt_entry_is_just_a_miss(shared_redis):
    replica = _replica()
    replica.set("k", {"v": 1})
    shared_redis.set(shared_redis.keys("pp:cache:*:k")[0], "{not json")
    assert replica.get("k") is None


def test_without_redis_the_cache_is_purely_in_process(monkeypatch):
    unconfigured = dataclasses.replace(redis_client.settings, redis_url="")
    monkeypatch.setattr(redis_client, "settings", unconfigured)
    replica_a, replica_b = _replica(), _replica()
    replica_a.set("k", {"v": 1})
    assert replica_a.get("k") == {"v": 1}
    assert replica_b.get("k") is None  # no sharing without Redis


# --------------------------------------------------------------------------- #
# Redis outage: degrade, never fail, never get slow
# --------------------------------------------------------------------------- #


class _DeadRedis:
    """Every command raises, and counts how many were attempted."""

    def __init__(self):
        self.calls = 0

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            self.calls += 1
            raise redis.ConnectionError("redis is down")

        return fail

    def register_script(self, source):
        return lambda **kwargs: (_ for _ in ()).throw(redis.ConnectionError("redis is down"))


def test_cache_falls_back_to_process_memory_when_redis_is_down(shared_redis, monkeypatch):
    dead = _DeadRedis()
    monkeypatch.setattr(redis_client, "_build_client", lambda url: dead)
    redis_client.reset_for_tests()

    replica = _replica()
    replica.set("k", {"v": 1})  # must not raise
    assert replica.get("k") == {"v": 1}  # served from this process


def test_breaker_stops_calling_redis_after_repeated_failures(shared_redis, monkeypatch):
    dead = _DeadRedis()
    monkeypatch.setattr(redis_client, "_build_client", lambda url: dead)
    redis_client.reset_for_tests()

    replica = _replica(versioned=False)
    for _ in range(20):
        replica.get("k")
    # 3 consecutive failures open the breaker; the other 17 never reach Redis.
    assert dead.calls == 3
    assert redis_client.get_redis() is None


def test_breaker_recovers_after_the_cooldown(shared_redis, monkeypatch):
    working = redis_client._build_client("x")
    dead = _DeadRedis()
    clients = iter([dead])
    monkeypatch.setattr(redis_client, "_build_client", lambda url: next(clients, working))
    short = dataclasses.replace(redis_client.settings, redis_breaker_cooldown_s=0.0)
    monkeypatch.setattr(redis_client, "settings", short)
    redis_client.reset_for_tests()

    replica = _replica(versioned=False)
    for _ in range(3):
        replica.get("k")
    # cooldown of 0 s: the breaker is already half-open, but the client built
    # earlier is the dead one - swap in the healthy one like a real recovery.
    redis_client._client = working
    replica.set("k", {"v": 2})
    assert replica.get("k") == {"v": 2}
    assert shared_redis.keys("pp:cache:k")


# --------------------------------------------------------------------------- #
# Feedback store
# --------------------------------------------------------------------------- #


def test_feedback_for_an_answer_served_by_another_replica_is_recognised(shared_redis):
    """POST /feedback lands on a different replica than the /ask it rates."""
    asking_replica = _replica("qa", versioned=False)
    feedback_replica = _replica("qa", versioned=False)
    asking_replica.set("trace-1", {"question": "q", "answer": "a"})
    assert feedback_replica.get("trace-1") == {"question": "q", "answer": "a"}


# --------------------------------------------------------------------------- #
# Rate limiter
# --------------------------------------------------------------------------- #


def test_limit_is_enforced_exactly_across_concurrent_callers(shared_redis):
    """200 simultaneous requests against a limit of 5: exactly 5 get through.
    This is the property the Lua script exists for - read-then-write from
    separate commands would let several replicas all admit the 'last' slot."""
    results = []
    results_lock = threading.Lock()
    barrier = threading.Barrier(50)

    def caller():
        barrier.wait()
        for _ in range(4):
            allowed = rate_limit.check_rate_limit("shared-key")
            with results_lock:
                results.append(allowed)

    threads = [threading.Thread(target=caller) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 200
    assert results.count(True) == 5


def test_different_keys_do_not_share_a_budget(shared_redis):
    for _ in range(5):
        assert rate_limit.check_rate_limit("key-a") is True
    assert rate_limit.check_rate_limit("key-a") is False
    assert rate_limit.check_rate_limit("key-b") is True


def test_rejected_requests_are_not_counted(shared_redis, monkeypatch):
    # A huge window pins "now" to one window index, so the key name is predictable.
    monkeypatch.setattr(rate_limit, "_WINDOW_SECONDS", 10**10)
    key_id = rate_limit.key_id_for("hammer")
    for _ in range(5):
        assert rate_limit.check_rate_limit("hammer") is True
    for _ in range(50):
        assert rate_limit.check_rate_limit("hammer") is False
    assert int(shared_redis.get(f"pp:rl:{key_id}:0")) == 5


def test_previous_window_still_counts_so_there_is_no_boundary_burst(shared_redis, monkeypatch):
    """The point of a sliding window over a fixed one: a caller who used the
    whole budget at the end of the previous window does not get a fresh one the
    instant the window rolls over."""
    monkeypatch.setattr(rate_limit, "_WINDOW_SECONDS", 10**10)
    limited = dataclasses.replace(rate_limit.settings, api_rate_limit_per_minute=100)
    monkeypatch.setattr(rate_limit, "settings", limited)
    key_id = rate_limit.key_id_for("bursty")
    shared_redis.set(f"pp:rl:{key_id}:-1", 100)  # spent the full budget in the previous window

    allowed = sum(rate_limit.check_rate_limit("bursty") for _ in range(100))

    # A fixed window would admit all 100. The previous window is still weighted
    # in by how much of it overlaps the last window-length, so far fewer fit.
    assert 0 < allowed < 100


def test_rate_limit_falls_back_to_per_process_counting_when_redis_is_down(shared_redis, monkeypatch):
    monkeypatch.setattr(redis_client, "_build_client", lambda url: _DeadRedis())
    redis_client.reset_for_tests()
    rate_limit._script = None
    before = rate_limit.RATE_LIMIT_FALLBACK._value.get()

    results = [rate_limit.check_rate_limit("fallback-key") for _ in range(8)]

    # Still enforced (5/min), just per process - NOT fail-open.
    assert results == [True] * 5 + [False] * 3
    assert rate_limit.RATE_LIMIT_FALLBACK._value.get() > before


def test_disabled_limit_never_touches_redis(shared_redis, monkeypatch):
    off = dataclasses.replace(rate_limit.settings, api_rate_limit_per_minute=0)
    monkeypatch.setattr(rate_limit, "settings", off)
    for _ in range(20):
        assert rate_limit.check_rate_limit("anyone") is True
    assert shared_redis.keys("pp:rl:*") == []
