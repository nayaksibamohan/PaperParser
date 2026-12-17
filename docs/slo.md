# Service level objectives

Targets live in code (`app/config.py`, `SLO_*` env vars) so the application, the alert rules and this page cannot silently disagree. Alerts are in `observability/prometheus/rules/alerts.yml`; what to do when one fires is in [runbooks/observability.md](runbooks/observability.md).

| # | SLI (what is measured) | Objective | Window | Alerts |
|---|---|---|---|---|
| 1 | **Availability**: share of API requests that do not return 5xx | 99% | 30 d | `ErrorBudgetBurnFast` (14.4× burn over 1 h and 5 min → page), `ErrorBudgetBurnSlow` (6× over 6 h and 30 min → ticket) |
| 2 | **Latency**: share of requests finishing within the target (goodput) | 95% within: `/search` 3 s, `/ask` 8 s, `/ask/stream` 8 s, `/ask/agentic` 12 s | rolling 30 min | `LatencySLOBreach`, `LatencySLOBreachSevere` |
| 3 | **Ingestion freshness**: p95 time from upload until a worker starts the document | ≤ 15 min | rolling | `IngestionQueueWaitHigh`, `IngestionBacklogStalled` |
| 4 | **Ingestion health**: documents ending `failed` | < 20% of attempts (alert needs ≥ 3 documents in 30 min) | rolling | `IngestionFailureRatioHigh` |
| 5 | **No poison messages**: messages in the dead-letter queue | 0 | instant | `DeadLetterQueueNotEmpty` |
| 6 | **Cost**: OpenAI spend | ≤ $5 / hour; per request ≤ $0.01 search, $0.02 ask, $0.05 agentic | 1 h | `OpenAICostBudgetExceeded` |
| 7 | **Answer quality**: share of answers rejected by the faithfulness judge | tracked, alerts on a sustained rise | 1 h | `FaithfulnessFailuresHigh`, `ModelVersionDrift` |

## Why these numbers

- **99%, not 99.9%.** A single-region side-project stack on one Postgres and one Qdrant cannot honestly promise more; 99% leaves ≈7 h/month of error budget. The burn-rate pairs (fast and slow) follow the multi-window method from the Google SRE workbook so a short blip does not page, but a steady leak does.
- **Latency as a ratio, not a percentile.** "95% of `/ask` within 8 s" is expressed as a goodput ratio, so the alert follows the configured target automatically and the error budget is meaningful (a p95 gauge cannot be burned down).
- **Streaming is measured twice.** `/ask/stream` total time uses the same 8 s target; time-to-first-token is tracked separately (RAG dashboard) because that is what the user feels.
- **Freshness is about queueing, not parsing.** Parsing time depends on the PDF; queue wait depends on capacity and is the part we can scale (`--scale worker=N`).
- **DLQ = 0** because every DLQ message is a document a user uploaded and never got.

## What is not covered yet

Multi-region or HA Postgres/Qdrant, synthetic probes from outside the stack, and per-tenant SLOs. The numbers above are targets, not measurements: the measured baseline is in [perf-baseline.md](perf-baseline.md).
