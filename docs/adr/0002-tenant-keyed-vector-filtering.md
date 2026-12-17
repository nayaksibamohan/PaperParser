# ADR 0002: Filter searches by document group, not by filename lists

Status: accepted

## Context
Every search sent the full list of the caller's filenames to Qdrant as a
filter. That list grows with the corpus, is rebuilt from Postgres per
request, and makes Qdrant evaluate a large `MatchAny`.

## Decision
- Every chunk carries `document_group_id`. The collection has a keyword
  payload index on it created with `is_tenant=True` (co-locates a tenant's
  vectors). Optional per-tenant HNSW (`m=0, payload_m=16`) is available via
  `QDRANT_PER_TENANT_HNSW`, off by default.
- Searches filter by group alone. Filenames are added only when the user
  explicitly narrowed the search, and then only narrow within the group.
- Indexes carry `payload_schema_version` (1 legacy / 2 group-labelled); a
  legacy index keeps the filename-list filter until reindexed.
- Labels are kept correct by: the worker stamping at index time, a post-index
  relabel if the document was claimed into another group meanwhile, an API
  relabel on claim, and `reindex verify` auditing labels.

## Consequences
+ Query cost is independent of the number of papers in the group; one
  isolation boundary that the database enforces.
- A mislabelled chunk is a cross-group leak risk, hence the audit.
- Postgres-side filename lists are still used elsewhere (object-key
  resolution, cache keys, tables/graph tools): follow-up work.
