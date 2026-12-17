# Runbook: reindexing the vector store

Use this to change the embedding model, the sparse model, or the collection
layout without downtime. The app only ever refers to the **alias**
(`QDRANT_COLLECTION`, default `research_papers`). Each physical index is a
versioned collection (`research_papers__v1`, `__v2`, ...) listed in the
Postgres `index_versions` table. Switching is one atomic alias update;
rolling back is the same operation in reverse.

All commands run from the repo root, with the same environment as the API:

```
docker compose run --rm api python -m app.reindex <command>
```

Index lifecycle: `building -> ready -> live -> standby -> retired` (`failed`
for abandoned builds). There is at most one `live` version, and one
candidate (`building`/`ready`) at a time.

## 0. One-time prerequisites

1. Re-run `scripts/postgres_paper_stores.sql` (idempotent) to create `index_versions`.
2. Deploy this version. On startup the API and worker call
   `bootstrap_serving_index`:
   - fresh install: creates `<alias>__v1`, points the alias at it;
   - existing plain `research_papers` collection with data: **left serving
     as-is** (legacy layout, searches still filter by filename list) until
     you reindex; see "Adopting a legacy collection" below;
   - alias already present: only the registry is healed.
3. `python -m app.reindex status` should show the live index.

## 1. Estimate

```
python -m app.reindex estimate [--price-per-million-tokens 0.02]
```

Same-model rebuild (e.g. adding group labels): vectors are copied, **no
embedding API cost**. New dense model: every stored `child_text` is
re-embedded; the estimate gives the token count and, with a price, the cost.

## 2. Build the candidate

```
python -m app.reindex build [--embedding-model text-embedding-3-large] [--embedding-dim 1024] [--sparse-model ...] [--note "why"]
```

This creates `__vN`, registers it `building`, **waits for workers to notice
it** (`INDEX_RESOLUTION_TTL_S` + 1 s) so new uploads dual-write to both
indexes, backfills from live, then verifies. Resumable: if interrupted,
`python -m app.reindex resume <collection>`.

## 3. Verify

```
python -m app.reindex verify <collection>
```

Compares per-file fingerprints (point count, id set, text hashes, group
labels) between live and candidate, repairs differences (files that changed
mid-build, labels, failed non-live writes), and repeats up to 3 rounds. A
clean candidate becomes `ready`. Re-run until `clean`.

## 4. Evaluation gate

```
python -m app.reindex evaluate <collection>
```

Runs `eval/eval_dataset.json` against live and candidate (each queried with
its own models) and records precision/recall/MRR. The gate passes when the
candidate is within `REINDEX_EVAL_TOLERANCE` (0.02) of live on all three.
Keep the dataset large enough to mean something; an empty set refuses to gate.

## 5. Switch

```
python -m app.reindex switch <collection>
```

Re-verifies immediately before switching, repoints the alias atomically, and
promotes the registry row (old live becomes `standby`, **still receiving
every write** so rollback loses nothing). Each API/worker process picks up
the change within `INDEX_RESOLUTION_TTL_S` (default 5 s); until then it
keeps using the old collection **with the old models**, so query and index
embeddings never mismatch. Response caches are cleared on change.

`--skip-eval` bypasses the gate; avoid it.

## 6. Watch for 24-48 hours

Dashboards/alerts: query error rate, p95 latency, `index_dual_write_failures_total`,
`index_resolution_errors_total`, `index_serving_changes_total`, retrieval eval.

## 7. Roll back (seconds)

```
python -m app.reindex rollback [--to <collection>]
```

Repoints the alias at the standby (most recent previous live). Exercise this
once in staging before you rely on it.

## 8. Retire

After the watch period:

```
python -m app.reindex retire <old-collection> [--delete-collection]
```

Retired indexes stop receiving writes. `--delete-collection` drops the collection
(irreversible; omit to keep it for a while).

## Adopting a legacy collection

If `status` reports the alias name is a plain collection, build and verify a
candidate as above. Qdrant cannot rename a collection, so the final switch
**deletes the plain collection and creates the alias in its place**, a gap
of milliseconds in which searches/uploads fail. Pause the workers, then:

```
python -m app.reindex switch <collection> --confirm-delete-legacy
```

A snapshot is attempted first (best effort). Legacy points whose document
has no row in Postgres are not copied (no group to label them with).

## Limits to know

- Reindexing re-embeds stored `child_text`; **chunking changes are not
  covered**: re-ingest the PDFs for those.
- Staleness window after a switch/rollback is at most the TTL, and always
  self-consistent (collection and models resolved together).
- If Qdrant is unreachable during resolution a process keeps its previous
  resolution rather than failing.

## Failure modes

| Symptom | Action |
|---|---|
| `build` says a candidate is already in flight | switch to it or `retire` it |
| `verify` never gets clean | heavy upload traffic; re-run, check `index_dual_write_failures_total` |
| `switch` refuses: eval not passed | investigate with `evaluate`; do not skip without a reason |
| API errors right after switch | `rollback`, then investigate |
