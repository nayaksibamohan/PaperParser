# ADR 0004: Stateless API replicas, shared state in Redis, bulkheaded CPU work

Status: accepted

## Context
The API was documented as "stateless" but kept three things in process memory:
the response cache, the rate-limit counters, and the feedback Q&A store; it also
fell back to a random JWT signing key per process. With one container that was
invisible. With several behind a load balancer:

- the cache hit rate divided by the replica count, and a restart emptied it;
- a 60/min limit became 60 x N per caller;
- `POST /feedback` usually hit a different replica than the `/ask` it rated and
  got "unknown trace id";
- a token issued by one replica was rejected by the others (random 401s).

Separately, every `/ask`, `/search` and `/ask/stream` is a blocking `def`
endpoint, so each in-flight request holds one of Starlette's 40 threads for its
whole LLM-bound life: requests queued before their handler started while the
CPU sat idle.

## Decision
- **Shared state in Redis** (`REDIS_URL`): cache, rate-limit counters, feedback
  Q&A store. One module (`app/redis_client.py`) owns the connection.
- **Redis is optional and fail-soft.** Unset = identical in-process behaviour
  (one replica, unit tests). Set but unreachable = per-process fallback, never
  an error: the cache degrades to a miss/local copy, the rate limiter to a
  per-process count (still enforced, not fail-open). A **circuit breaker**
  (3 consecutive failures -> skip Redis for 5 s) keeps an outage from adding the
  socket timeout to every request.
- **Cache invalidation by epoch**, not by deleting keys: keys embed a counter in
  Redis; a reindex/alias switch `INCR`s it, orphaning every old entry on every
  replica at once (O(1)); TTL reclaims the space. Each process memoises the
  epoch for 1 s, which bounds cross-replica staleness at roughly what the index
  resolution TTL already allows.
- **Rate limiting = sliding-window counter in one Lua script**: atomic across
  replicas, uses Redis's clock (not the replicas'), constant memory per key, no
  2x burst at a window boundary. Rejected requests are not counted.
- **JWT secret is mandatory** (>= 32 chars) and checked at startup; the API
  refuses to start without it unless `ALLOW_EPHEMERAL_JWT_SECRET=true`.
- **Gateway** (nginx) in front of N `api` replicas with per-request DNS
  resolution, so replicas can be added/removed without reloading nginx; streaming
  endpoints are unbuffered; POSTs are never retried on another replica.
  `/healthz` (liveness, no dependencies) vs `/readyz` (models loaded, Postgres and
  Qdrant reachable; Redis reported but not required).
- **Thread pool sized up (128) and CPU work bulkheaded**: a semaphore sized to
  the core count wraps the cross-encoder and SPLADE inference, with a wait
  timeout that sheds load with a 503 + `Retry-After`. Postgres pool sized
  explicitly (10 + 10 per process).

## Consequences
+ Throughput scales with replicas; cache hit rate and rate limits no longer
  depend on which replica a request lands on; restarts keep the cache warm.
+ Redis outage = degraded (more LLM spend, looser per-fleet limit), not down.
+ A misconfigured replica fails at startup, not at 2 a.m. with intermittent 401s.
- One more moving part to run and monitor (`paperparser_redis_errors_total`,
  `paperparser_redis_breaker_open`).
- During an outage the fleet-wide rate limit is `limit x replicas`.
- Several replicas each `INCR` the epoch when they notice the same index switch,
  so the cache is cold for a few seconds after a switch (harmless).
- Startup memory is N x (reranker + SPLADE models).
- Postgres connections = (pool + overflow) x (API + worker replicas) - must stay
  under `max_connections` (or add PgBouncer).

## Alternatives considered
- **Sticky sessions instead of shared state**: fixes the cache and feedback
  symptoms per user but not the rate limit, and defeats load balancing and
  failover.
- **Rewrite the request path to native async** (AsyncOpenAI, async Qdrant and
  SQLAlchemy): the only way to stop holding a thread while waiting on the
  LLM, but it touches the whole retrieval/generation/agent stack (~3k lines)
  and its tracing/cost context handling. Deferred on purpose: with a pool of 128
  per replica the next ceiling is the model provider's rate limit, not threads.
  Revisit when `paperparser_threadpool_borrowed_tokens` stays near
  `..._total_tokens` while CPU is low (see docs/runbooks/scaling-out.md).
- **Fixed-window or token-bucket limiter**: fixed window allows a 2x burst at
  the boundary; token bucket needs per-key timestamps and refill state for no
  practical gain here.
- **Delete matching keys on index switch (SCAN/DEL)**: O(keys), racy against
  replicas still writing the old index's answers, and blocks Redis.
- **Fail open when Redis is down**: simplest, but removes the guard against
  runaway LLM cost exactly when something is already wrong.
