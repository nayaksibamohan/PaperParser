# Ingestion reliability runbook

Covers the worker lease (heartbeat), the dead-letter queue, the cleanup outbox
and the reconciler. Design rationale: ADR 0003.

## 1. Worker lease (visibility heartbeat)
- The queue's visibility timeout is deliberately short (`SQS_VISIBILITY_TIMEOUT_S`,
  default 120). While a job runs, the worker renews it every
  `SQS_HEARTBEAT_INTERVAL_S` (40s) up to `SQS_HEARTBEAT_MAX_TOTAL_S`.
  A crashed worker therefore stops renewing and its message is retried within
  about two minutes; a slow paper is never delivered twice.
- The worker handles `SQS_MAX_MESSAGES` (1) at a time, so a message never waits
  hidden behind another job.
- On a failure the message is re-hidden for `retry_delay_s(receive_count)`
  (30s, 60s, 120s ... capped at 600s) instead of being retried immediately.
  After `SQS_MAX_RECEIVE_COUNT` (5) receives SQS moves it to the DLQ.
- The queue-level timeout in `init-aws.sh` is overridden per receive.

Try it: set `SQS_VISIBILITY_TIMEOUT_S=15` and `SQS_HEARTBEAT_INTERVAL_S=5`,
upload a large PDF, watch `paperparser_sqs_visibility_extensions_total` rise and
confirm the message is processed once. Kill the worker mid-job: the message
returns after ~15s and another worker finishes it.

## 2. Dead-letter queue
```
python -m app.dlq status                     # depths of main queue and DLQ
python -m app.dlq list --limit 20            # what failed (no messages consumed)
python -m app.dlq replay [--object-key K]    # send back to the main queue
python -m app.dlq purge --yes [--object-key K]  # give up on them
```
Same operations over HTTP (admin only): `GET /admin/dlq`, `POST /admin/dlq/replay`,
`POST /admin/dlq/purge?confirm=true`.
- Replay is send-then-delete: a failure can duplicate a message, never lose it.
  Replayed papers go back to `uploaded`.
- Purge marks papers still waiting as `failed` ("Abandoned"); finished papers
  are untouched.
- Alert on `paperparser_sqs_queue_messages{queue="dlq",state="visible"} > 0`.
- Find the cause first (`status_detail` on the document, worker logs), then replay.

## 3. Cleanup outbox
```
python -m app.outbox status
python -m app.outbox run
python -m app.outbox retry-dead
```
HTTP: `GET /admin/outbox`, `POST /admin/outbox/retry-dead`.
- `pending` rows are normal for seconds; a growing `oldest_pending_seconds`
  means a store is down or the runner is not running.
- `dead` rows need a human: read `last_error`, fix the cause, `retry-dead`.
- Alert on `paperparser_outbox_entries{status="dead"} > 0`.

Try it: stop Qdrant, delete a paper through the API (it returns 200, rows appear
as pending with `last_error`), start Qdrant, and watch them complete.

## 4. Reconciler
```
python -m app.reconcile                 # report only
python -m app.reconcile --repair        # enqueue cleanup / re-queue ingestion
python -m app.reconcile --strict        # exit 1 when anything is inconsistent
```
HTTP: `POST /admin/reconcile?repair=false`.
Findings: `vectors_orphaned`, `tables_orphaned`, `graph_orphaned`,
`signatures_orphaned` (data for a paper nobody wants), `vectors_missing`
(finished paper with no vectors; repair re-sends the ingestion message),
`s3_object_missing`, `s3_unreferenced` (older than `RECONCILE_GRACE_S`; never
auto-deleted), `outbox_dead`.
- Runs hourly in the API (`RECONCILE_INTERVAL_S`); repair is off unless
  `RECONCILE_AUTO_REPAIR=true`. One run at a time (advisory lock).
- Non-zero `paperparser_reconcile_findings{kind}` for more than one cycle is an
  incident; zero is the healthy state.

## Applying to an existing database
`create_all` only creates the table in dev/tests. For other databases run the
updated `scripts/postgres_paper_stores.sql` (the `cleanup_outbox` DDL is
idempotent).
