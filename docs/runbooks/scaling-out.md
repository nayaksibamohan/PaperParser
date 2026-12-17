# Runbook: scaling out the API

Design and trade-offs: [ADR 0004](../adr/0004-stateless-api-replicas.md).

```
browser -> web (nginx) -> gateway (nginx) -> api replica 1..N -> Postgres / Qdrant / OpenAI
                                                  \-> Redis (cache, rate limit, feedback)
```

## Run N replicas

```bash
API_REPLICAS=3 docker compose up -d        # or put API_REPLICAS=3 in .env
docker compose up -d --scale api=4         # change the count of a running stack
docker compose ps api                      # every replica should be (healthy)
```

Before the first start, `.env` needs a real signing secret - the API refuses to
start without one:

```bash
python -c "import secrets; print('JWT_SECRET_KEY=' + secrets.token_hex(32))" >> .env
```

Budget memory: every replica loads the reranker and the SPLADE model.

## Check that it is really scaled out

| Check | Command / metric | Healthy |
|---|---|---|
| All replicas up | `docker compose ps api` | N rows, `healthy` |
| Gateway sees them | `for i in $(seq 20); do curl -s localhost:8000/health; done` and watch `docker compose logs api` | requests spread over replicas |
| Metrics per replica | Prometheus `up{job="paperparser-api"}` | N series, all 1 |
| Cache is shared | `redis-cli -h localhost --scan --pattern 'pp:cache:*' \| head` (via `docker compose exec redis redis-cli ...`) | keys present; `paperparser_cache_hits_total` rate does not drop as N grows |
| Rate limit is shared | send > `API_RATE_LIMIT_PER_MINUTE` requests with one token | 429s start at the limit, not at limit x N |
| Feedback works across replicas | POST /feedback right after /ask, repeat | no "unknown trace id" 404s |

Compare throughput for 1/2/4 replicas with `loadtest/run_scaling_comparison.sh`
and record the numbers in `docs/perf-baseline.md`.

## What to watch

| Signal | Metric | Meaning |
|---|---|---|
| Thread pool saturated | `paperparser_threadpool_borrowed_tokens` ~ `paperparser_threadpool_total_tokens` while CPU is low | requests queue before running; raise `API_THREADPOOL_SIZE` or add replicas. If it persists at 128+ the next step is async I/O (ADR 0004) |
| CPU slots saturated | `paperparser_cpu_bulkhead_waiting`, `paperparser_cpu_bulkhead_wait_seconds` | rerank/SPLADE is the bottleneck: add replicas/cores, not threads |
| Load being shed | `paperparser_cpu_bulkhead_shed_total` (clients see 503 + `Retry-After`) | saturated beyond `CPU_BULKHEAD_TIMEOUT_S` |
| DB pool exhausted | `paperparser_db_pool_checked_out` ~ `paperparser_db_pool_capacity` | raise `DB_POOL_SIZE` **and** check the fleet total below |
| Redis trouble | `paperparser_redis_errors_total`, `paperparser_redis_breaker_open` | API is running degraded (see below) |
| Rate limit falling back | `paperparser_rate_limit_local_fallback_total` rising | limits are per replica right now |

Postgres connection budget: `(DB_POOL_SIZE + DB_MAX_OVERFLOW) x (API replicas +
worker replicas)` must stay under Postgres `max_connections` (default 100). With
the defaults that is 20 per process: 2 API + 3 workers = 100 - already at the
limit. Lower the pool, raise `max_connections`, or put PgBouncer in front.

## Failure modes

| Symptom | Cause | Fix |
|---|---|---|
| API container restart-loops, log says `JWT_SECRET_KEY is not set` | no signing secret in `.env` | add `JWT_SECRET_KEY` (>= 32 chars). Dev-only: `ALLOW_EPHEMERAL_JWT_SECRET=true` with one replica |
| Users get random 401s after login | replicas have different `JWT_SECRET_KEY` (or the dev flag with N > 1) | one shared secret in `.env` |
| Log: `redis_breaker_opened`, `redis_unreachable_at_startup_running_degraded` | Redis down/unreachable | `docker compose ps redis`, `docker compose logs redis`. The API keeps serving: cache misses (more LLM cost), per-process rate limits. It recovers by itself within `REDIS_BREAKER_COOLDOWN_S` of Redis returning |
| Log: `redis_not_configured_shared_state_is_per_process` with N > 1 | `REDIS_URL` empty | set `REDIS_URL=redis://redis:6379/0` |
| Gateway returns 502 right after scaling/restarting | replica not up yet; nginx re-resolves every 5 s and fails over for GETs | wait; check `docker compose ps api` |
| Streamed answers arrive all at once | something between client and API is buffering | the gateway and web nginx set `proxy_buffering off`; check any extra proxy you added |
| `/readyz` is 503 | still loading models (`starting`), or Postgres/Qdrant unreachable (see `checks` in the body) | `curl -s localhost:8000/readyz`; first start downloads models (up to ~5 min) |
| Stale answers for a few seconds after a reindex switch | replicas notice the switch within `INDEX_RESOLUTION_TTL_S` and the cache epoch is memoised for `CACHE_EPOCH_TTL_S` | expected; bounded by those two settings |

## Rolling restart

`docker compose up -d --no-deps --build api` replaces replicas; each gets
`stop_grace_period` (40 s) to finish in-flight answers (`uvicorn
--timeout-graceful-shutdown 30`), and the gateway fails GETs over to the others
meanwhile. A POST that was in flight on a replica being killed is not retried
automatically.
