# Observability runbook

Everything here starts with `docker compose up`. Nothing needs to be installed on the host.

| What | URL | Notes |
|---|---|---|
| Grafana | http://localhost:3000 | anonymous Viewer; admin password is `GRAFANA_ADMIN_PASSWORD` |
| Prometheus | http://localhost:9090 | Status → Targets shows one row per api/worker replica |
| Alertmanager | http://localhost:9093 | firing alerts, silences |
| Tempo | via Grafana → Explore → Tempo | search by `trace_id` |

Dashboards (folder *PaperParser*): **API** (latency, errors, saturation), **RAG** (cost, cache hit rate, faithfulness, TTFT), **Ingestion** (queue depth, per-stage latency, DLQ, outbox).

## Tracing one upload end to end

1. Upload a PDF through the UI or `POST /documents/upload`. The API writes its trace context into the S3 object metadata (`traceparent`).
2. The worker reads it with `head_object` and continues the same trace, so one trace spans upload → parse → chunk → embed → index → finalize.
3. In Grafana → Explore → Tempo, search `{ resource.service.name = "paperparser-worker" && name = "ingest.document" }`, or paste a `trace_id`. Every log line and every `/ask` response carries the same `trace_id`.

If the worker span is a separate trace, the object was uploaded while `OTEL_ENABLED=false`, or was written by something other than the API.

## Scaling workers

`docker compose up -d --scale worker=3`. Prometheus discovers replicas through DNS, so each one shows as its own `instance`. Use the `instance` filter on the Ingestion dashboard to compare them.

## Firing a test alert on purpose

```bash
./observability/fire-test-alert.sh dlq      # real: puts a message in the DLQ -> DeadLetterQueueNotEmpty after ~1 min
./observability/fire-test-alert.sh synthetic  # POSTs a fake alert straight to Alertmanager (tests routing only)
```

Clear the DLQ afterwards: `docker compose exec localstack awslocal sqs purge-queue --queue-url http://localhost:4566/000000000000/pdf-processing-dlq`.

## Alerts

Each section is the target of the alert's `runbook_url`. General rule: open the dashboard named, find the trace of a slow or failed request, then act.

### TargetDown
A scrape target has been unreachable for 2 minutes. Prometheus → Targets shows which. `docker compose ps`, then `docker compose logs <service>`. For the worker, a crash loop usually means a bad model/config; for the API, check the DB.

### ErrorBudgetBurn
More than the allowed share of requests are 5xx (99% availability SLO; fast = 14.4× burn over 1h, slow = 6× over 6h). API dashboard → *Errors by route*, pick the route, then open a failing trace in Tempo. Common causes: Postgres or Qdrant down, OpenAI outage (see OpenAIErrorRateHigh).

### LatencySLOBreach
Too few requests are inside their target (search 3 s, ask 8 s, ask_stream 8 s, ask_agentic 12 s; configured in `app/config.py`). Open a slow trace and read the waterfall: slow `openai.*` spans mean the provider, slow `retrieval.hybrid_search` means Qdrant, a long gap before the handler's first span means threadpool/DB-pool saturation (see below).

### ThreadpoolSaturated
All anyio worker threads are busy, so sync endpoints queue before they start. Look at *in-flight requests* and the threadpool panel. Mitigate: reduce concurrency per replica or scale the API; long term, move blocking calls off the pool.

### DatabasePoolNearLimit
SQLAlchemy connections are almost all checked out. Find the span holding the connection (long `db` spans in Tempo), and look for requests that hold a session across an OpenAI call.

### DeadLetterQueueNotEmpty
A message failed `maxReceiveCount` times. Follow `ingestion-reliability.md` (inspect, fix the cause, redrive). Find the cause in worker logs by the document id in the message.

### IngestionBacklogStalled
The queue has messages but nothing is being consumed. Check that workers are up (TargetDown) and not stuck: the *stage latency* panel shows the stage that stopped finishing.

### IngestionQueueWaitHigh
p95 time from upload to the start of processing exceeds 15 minutes. The workers cannot keep up: scale them (`--scale worker=N`) or find the slow stage on the Ingestion dashboard.

### IngestionFailureRatioHigh
Many documents end in `failed`. `SELECT status, error FROM documents ORDER BY updated_at DESC LIMIT 20;`, then the worker logs. Typical: a bad PDF batch, or an embedding or OpenAI failure.

### SqsLeaseLost
A worker lost its visibility timeout mid-document, so the message was redelivered. Increase the visibility timeout or find the stage that exceeds it (heartbeat should extend it; check heartbeat errors in the worker log).

### OutboxBacklog
Outbox rows are not being drained to the queue. Check the worker/relay logs and SQS reachability.

### OutboxDeadEntries
Outbox entries exhausted their retries. Inspect them in Postgres, fix the cause, reset their state.

### ReconcileFindings
The reconcile job found drift between Postgres and Qdrant/S3. See `reindex.md` and the reconcile job's log for the affected document ids.

### ReconcileNotRunning
No reconcile run recently. Check that the job is scheduled and the worker is running.

### OpenAICostBudgetExceeded
Spend over the hourly budget (default $5/h). RAG dashboard → *cost by call type*. Look for a client in a retry loop, an agentic query storm, or a cache that stopped hitting. Rate-limit the offender or lower the budgets.

### OpenAIErrorRateHigh
OpenAI calls are failing (429/5xx/timeouts). Check the provider status page; the retry spans in Tempo show whether rate limits are the cause.

### FaithfulnessFailuresHigh
The faithfulness judge rejects a rising share of answers. Compare with a recent model or prompt change (ModelVersionDrift) and an index change (blue-green alias swap). Re-run the eval suite.

### ModelVersionDrift
The provider reports a different model version than before, so behavior may have changed silently. Re-run the eval suite before trusting new results; pin a dated model snapshot if available.
