# Performance baseline

> **Status: methodology complete, numbers not yet recorded.** The tooling below was written and its parts unit-checked (PDF generator, report parser), but the full run needs Docker and was not executed when this was written. Every cell marked `—` must be filled in from a real run before this page is quoted. Do not publish invented numbers.

## How to reproduce

```bash
pip install -r loadtest/requirements.txt
python scripts/create_admin.py admin@example.com        # once; then:
export LOADTEST_EMAIL=admin@example.com LOADTEST_PASSWORD=...
./loadtest/run_baseline.sh                               # ~50 min; QUICK=1 for a 10-minute smoke run
```

The script starts the stack with `docker-compose.loadtest.yml` (see below), seeds a synthetic corpus, runs each scenario, and writes one markdown section per scenario to `loadtest/results/*.md` plus `ingestion_burst.json`. Grafana (http://localhost:3000) records the same window, so the **API**, **RAG** and **Ingestion** dashboards can be screenshotted for each run.

## What is and is not being measured

`STUB_EXTERNALS=true` replaces OpenAI chat and embeddings with `app/stubs.py`: valid responses, hash-based embeddings, and **simulated latency** (defaults: chat 1200 ms, embeddings 80 ms, stream TTFT 400 ms, 15 ms/token, ±30% jitter; see `STUB_*` in `env.example`). Consequences:

- Measured: FastAPI, auth and access-control queries, Postgres, Qdrant hybrid search, the cross-encoder reranker, the cache, serialisation, the worker pipeline.
- **Not** measured: real OpenAI latency, rate limits (429s) or cost. Real end-to-end latency is roughly *measured latency − stub latency + real provider latency*; the stub latencies are recorded so that subtraction is possible.
- The rate limiter and relevance threshold are relaxed (`API_RATE_LIMIT_PER_MINUTE=0`, `RELEVANCE_SCORE_THRESHOLD=0.0`) because otherwise the limiter, not the app, saturates first.

## Environment (fill in)

| Item | Value |
|---|---|
| Machine / CPU / RAM | — |
| Docker CPU/RAM limits | — |
| Commit | — |
| Corpus | 200 synthetic papers × 20 child chunks (`--docs`) |
| Worker replicas | 1 |
| Stub latencies | defaults above |

## Scenarios

| Scenario | Load profile | Question it answers |
|---|---|---|
| `ramp` | 10 steps of 1 min up to `LOADTEST_MAX_USERS` (default 100), 50% repeated questions | where does latency leave the SLO, and what saturates first |
| `soak` | hold MAX/2 users for 30 min | leaks and drift: memory, DB pool, queue growth |
| `cache-hit` | 95% repeated questions, 10 min | cost and latency when the cache works |
| `cache-miss` | 0% repeated, 10 min | worst case: every request runs retrieval + rerank + generation |
| `ingestion-burst` | 50 distinct 3-page PDFs uploaded at once, 1 worker | time-to-done, docs/min, slowest stage |

Task mix per user: `/search` 5 : `/ask` 3 : `/ask/stream` 2, think time 0.5–2 s. `/ask/agentic` is excluded (the stub does not drive tool loops).

## Results

### Query path (fill from `loadtest/results/<scenario>.md`)

| Scenario | Peak RPS before p95 > SLO | p50 / p95 / p99 `/ask` (ms) | Error rate | What saturated first |
|---|---:|---|---:|---|
| ramp | — | — | — | — |
| soak (30 min) | — | — | — | — |
| cache-hit | — | — | — | — |
| cache-miss | — | — | — | — |

Saturation evidence to cite for "what saturated first": threadpool borrowed/total, DB pool checked-out/capacity, in-flight requests (all printed by `report.py`), plus container CPU from `docker stats` and Qdrant latency from the Qdrant scrape.

### Ingestion burst (fill from `ingestion_burst.json`)

| Docs | Wall time | Docs/min | Time-to-done p50 / p95 / max | Slowest stage (p95) | Failures |
|---:|---|---:|---|---|---:|
| 50 | — | — | — | — | — |

### Findings and next steps

_To write after the run: the first bottleneck, the evidence, the change that would move it (more threadpool, more replicas, an async DB driver, batching embeddings), and the re-measured result after that change._

## Scaling out (Phase 6)

> **Status: not yet measured.** Fill from a real run; do not quote the `—` cells.

Same stubbed-LLM setup, same corpus, only the number of API containers changes:

```bash
./loadtest/run_scaling_comparison.sh            # 1, 2 and 4 replicas -> loadtest/results/scale-<N>.md
```

What changed in the API for this phase (ADR 0004): response cache, rate limit and feedback store moved to Redis; thread pool 40 -> 128; CPU inference bulkheaded to the core count; Postgres pool sized explicitly.

| API replicas | Peak RPS before p95 > SLO | p50 / p95 `/ask` (ms) | Cache hit rate | Error rate | What saturated first |
|---:|---:|---|---:|---:|---|
| 1 | — | — | — | — | — |
| 2 | — | — | — | — | — |
| 4 | — | — | — | — | — |

Expected shape (a hypothesis to confirm or refute, not a result): RPS rises with replicas until Postgres, Qdrant or the machine's cores saturate; the cache hit rate stays flat as replicas are added (it divided by N when the cache was per process).
