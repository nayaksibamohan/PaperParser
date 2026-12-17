# ADR 0001: Alias-based blue-green vector index with a version registry

Status: accepted

## Context
The app addressed one physical Qdrant collection by name. Changing the
embedding model or index layout meant rebuilding it in place: downtime or
wrong results, no rollback, and nothing recording which model produced the
vectors, so a query could be embedded with a different model than the data.

## Decision
- The app refers only to an alias (`QDRANT_COLLECTION`). Physical indexes are
  versioned collections `<alias>__vN`.
- A Postgres table `index_versions` records each version's embedding model,
  dimension, sparse model, payload schema, status and eval result. A partial
  unique index guarantees one `live` row. **The Qdrant alias is the
  authority**; the registry is healed to match it.
- Queries resolve alias -> physical collection -> registry row and embed with
  that row's models (TTL-cached together, so the pair is always consistent).
- Writes go to every active index (live + building/ready/standby). A live
  failure fails the ingest; other failures are counted and repaired by
  `verify`.
- Reindex = build -> verify (fingerprints) -> eval gate -> atomic alias switch
  -> watch -> retire. Rollback is the same alias switch; the standby stays
  current because it keeps receiving writes.

## Consequences
+ Zero-downtime model changes, rollback in seconds, auditable history.
+ Query/index embedding mismatch is structurally prevented.
- Dual-write adds write cost during a reindex; one candidate at a time.
- Processes lag a switch by up to the resolution TTL (default 5 s).
- Adopting a pre-alias collection needs a short pause (Qdrant cannot rename).
- Chunking changes still require re-ingestion.

## Alternatives considered
- Rebuild in place: downtime, no rollback.
- Registry as authority: can disagree with what Qdrant serves.
- Snapshot/restore for rollback: minutes, not seconds.
