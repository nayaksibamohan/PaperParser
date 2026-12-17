# ADR 0003: Cross-store cleanup through a transactional outbox

Status: accepted

## Context
A paper lives in four places: its Document row (Postgres), derived rows
(tables, graph edges, dedup signatures; Postgres), vectors (Qdrant) and the PDF
(S3). Deleting or superseding it used to be: change the row, then call each
store in turn, ignoring failures. A crash or an outage between the steps left
vectors for a paper that no longer existed - still searchable, never cleaned.
There is no distributed transaction across Postgres, Qdrant and S3.

## Decision
- The *decision* to clean up is made durable in the same Postgres transaction
  as the Document change: `cleanup_outbox` rows (`purge_vectors`,
  `purge_tables`, `purge_graph`, `purge_signature`, `delete_s3_object`).
- A runner (inline right after the request, plus a background loop in the API
  and worker) claims due rows with `FOR UPDATE SKIP LOCKED` and a lease
  (`locked_until`), runs the step, and marks it done. Failures back off
  exponentially; after `OUTBOX_MAX_ATTEMPTS` the row is `dead` (alerting, then
  `retry-dead` once the cause is fixed).
- Delivery is at-least-once; every step is idempotent (delete-by-filename).
- A partial unique index allows one pending row per (action, object key), so
  repeated deletes/reconcile runs do not pile up.
- Stale guard: if a live Document exists for the key when a step runs (the
  paper was re-uploaded), the step is skipped. A late cleanup never destroys
  newer data.
- A reconciler (`python -m app.reconcile`, hourly in the API) treats Postgres
  as the source of truth and reports orphans, finished papers without vectors,
  missing/unreferenced S3 objects and dead outbox rows. Repair only enqueues
  outbox rows or re-sends the ingestion message; it never deletes directly. It
  reads the stores first and Documents last, re-checks each candidate, and is
  serialized by a Postgres advisory lock.

## Alternatives considered
- Saga/compensating deletes in request code: no durable record when the
  process dies mid-way.
- Change-data-capture / Debezium: right at larger scale, heavy for this system.
- Qdrant-side TTL or "soft delete" flag filtered at query time: hides the
  problem, leaves the data.

## Consequences
+ A delete can no longer be half-done silently; failures are visible, retried
  and measurable (`paperparser_outbox_*`, `paperparser_reconcile_*`).
+ No new infrastructure; the queue is the database we already run.
- Cleanup is eventually consistent (seconds normally, longer during an outage).
- Postgres carries the queue load; fine at this volume, revisit at much higher
  delete rates.
