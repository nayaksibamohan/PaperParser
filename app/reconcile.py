"""Reconciliation: prove the stores agree, and fix what can be fixed safely.

Postgres (the Document table) is the source of truth. Qdrant chunks, the S3
object and the derived tables (extracted tables, knowledge-graph edges, dedup
signatures) are *derived* from it. The cleanup outbox (app.outbox) keeps them
in step in the normal case; this module is the safety net for everything else:
a bug that skipped a step, a file dropped straight into S3, a restore from a
backup, a manual edit.

    python -m app.reconcile              # report only
    python -m app.reconcile --repair     # also fix what is safe to fix
    python -m app.reconcile --strict     # exit 1 if anything is inconsistent (for cron/CI)

It also runs periodically inside each worker (RECONCILE_INTERVAL_S, report-only
unless RECONCILE_AUTO_REPAIR=true; a Postgres advisory lock makes sure only one
worker runs it at a time) and on demand via POST /admin/reconcile.

What it checks (each result is a Prometheus gauge, paperparser_reconcile_findings{kind}):

  vectors_orphaned        chunks in Qdrant for a paper that has no Document, or a
                          deleted/superseded one, and no cleanup in progress
                          -> repair: enqueue the cleanup (outbox)
  tables_orphaned         extracted tables of such a paper            -> repair: same
  graph_orphaned          knowledge-graph edges of such a paper       -> repair: same
  signatures_orphaned     dedup signature of such a paper             -> repair: same
  vectors_missing         Document says `done` but Qdrant has no chunks
                          -> repair: send the paper through ingestion again
                             (only if its PDF is still in S3)
  s3_object_missing       Document says `done` but its PDF is gone    -> report only
  s3_unreferenced         PDF in S3 older than the grace period with no Document
                          -> report only (could be a lost S3 event: replaying the
                             ingestion is a human decision)
  outbox_dead             cleanup steps that ran out of retries       -> report only
                          (python -m app.outbox retry-dead once fixed)

Nothing destructive happens without --repair, and even then a repair only ever
*enqueues* cleanup through the outbox (so it is retried, logged and can be
inspected) or re-queues an ingestion; it never deletes anything directly.

Races: a snapshot of four systems is never atomic, and a paper being ingested
or deleted while it is taken can look inconsistent. So (1) the stores are read
first and the Document table last (a paper's Document row is created before any
of its data), and (2) every candidate is re-checked individually - Document
status, in-progress cleanup, current Qdrant count - before it is reported or
repaired.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, text

from app import outbox
from app.aws_clients import build_s3_client, build_sqs_client
from app.config import settings
from app.db import _get_engine, get_session
from app.logging_config import get_logger
from app.metrics import RECONCILE_FINDINGS, RECONCILE_LAST_SUCCESS_TIMESTAMP, RECONCILE_RUNS
from app.models import DedupSignature, Document, ExtractedTableRecord, KnowledgeGraphEdge
from app.qdrant_store import count_points, get_qdrant_client, scroll_points

logger = get_logger(__name__)

VECTORS_ORPHANED = "vectors_orphaned"
TABLES_ORPHANED = "tables_orphaned"
GRAPH_ORPHANED = "graph_orphaned"
SIGNATURES_ORPHANED = "signatures_orphaned"
VECTORS_MISSING = "vectors_missing"
S3_OBJECT_MISSING = "s3_object_missing"
S3_UNREFERENCED = "s3_unreferenced"
OUTBOX_DEAD = "outbox_dead"

ALL_KINDS = (
    VECTORS_ORPHANED,
    TABLES_ORPHANED,
    GRAPH_ORPHANED,
    SIGNATURES_ORPHANED,
    VECTORS_MISSING,
    S3_OBJECT_MISSING,
    S3_UNREFERENCED,
    OUTBOX_DEAD,
)

# Which outbox step cleans which orphan kind.
_ORPHAN_ACTIONS = {
    VECTORS_ORPHANED: outbox.ACTION_PURGE_VECTORS,
    TABLES_ORPHANED: outbox.ACTION_PURGE_TABLES,
    GRAPH_ORPHANED: outbox.ACTION_PURGE_GRAPH,
    SIGNATURES_ORPHANED: outbox.ACTION_PURGE_SIGNATURE,
}

# A paper with no Document row, or one in these states, is not wanted any more.
_NOT_WANTED_STATUSES = frozenset({"deleted", "superseded"})
# Arbitrary fixed 64-bit key: only one reconciler at a time across all hosts.
_ADVISORY_LOCK_KEY = 7_319_204_551_020_061


@dataclass
class ReconcileReport:
    started_at: str
    finished_at: str | None = None
    repair: bool = False
    counts: dict[str, int] = field(default_factory=lambda: {kind: 0 for kind in ALL_KINDS})
    examples: dict[str, list[str]] = field(default_factory=lambda: {kind: [] for kind in ALL_KINDS})
    repaired: dict[str, int] = field(default_factory=lambda: {kind: 0 for kind in ALL_KINDS})
    notes: list[str] = field(default_factory=list)

    @property
    def total_findings(self) -> int:
        return sum(self.counts.values())

    def add(self, kind: str, key: str, example_limit: int) -> None:
        self.counts[kind] += 1
        if len(self.examples[kind]) < example_limit:
            self.examples[kind].append(key)

    def as_dict(self) -> dict:
        data = asdict(self)
        data["total_findings"] = self.total_findings
        return data


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------


def qdrant_point_counts(client, collection: str) -> dict[str, int]:
    """{filename: number of points} for the live collection. Uses Qdrant's
    facet API (one cheap request, served from the filename payload index) and
    falls back to scrolling every point's filename where facet is not
    available (older servers, the in-memory client)."""
    try:
        response = client.facet(collection_name=collection, key="filename", limit=1_000_000, exact=True)
        return {str(hit.value): int(hit.count) for hit in response.hits}
    except Exception:
        counts: dict[str, int] = {}
        for page in scroll_points(client, collection, batch_size=1000, with_payload=["filename"]):
            for point in page:
                name = (point.payload or {}).get("filename")
                if name:
                    counts[name] = counts.get(name, 0) + 1
        return counts


def s3_objects(s3_client) -> dict[str, datetime]:
    """{key: last modified} for every PDF in the bucket."""
    found: dict[str, datetime] = {}
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=settings.s3_bucket_name):
        for item in page.get("Contents", []) or []:
            found[item["Key"]] = item["LastModified"]
    return found


def derived_filenames() -> dict[str, set[str]]:
    with get_session() as session:
        return {
            TABLES_ORPHANED: set(session.execute(select(ExtractedTableRecord.filename).distinct()).scalars()),
            GRAPH_ORPHANED: set(session.execute(select(KnowledgeGraphEdge.filename).distinct()).scalars()),
            SIGNATURES_ORPHANED: set(session.execute(select(DedupSignature.filename)).scalars()),
        }


def document_statuses() -> dict[str, str]:
    with get_session() as session:
        return dict(session.execute(select(Document.object_key, Document.status)).all())


def _document_status(object_key: str) -> str | None:
    with get_session() as session:
        return session.execute(select(Document.status).where(Document.object_key == object_key)).scalar_one_or_none()


def _is_unwanted(status: str | None) -> bool:
    return status is None or status in _NOT_WANTED_STATUSES


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def run_once(
    *,
    s3_client,
    qdrant_client,
    sqs_client=None,
    main_queue_url: str | None = None,
    repair: bool = False,
    collection: str | None = None,
    example_limit: int = 50,
    now: datetime | None = None,
) -> ReconcileReport:
    collection = collection or settings.qdrant_collection
    now = now or datetime.now(timezone.utc)
    report = ReconcileReport(started_at=now.isoformat(), repair=repair)

    # 1. The derived stores first, Postgres' Document table LAST (see the module docstring).
    point_counts = qdrant_point_counts(qdrant_client, collection)
    objects = s3_objects(s3_client)
    derived = derived_filenames()
    statuses = document_statuses()
    in_progress = outbox.open_object_keys()

    # 2. Orphans: derived data for a paper nobody wants, with no cleanup already under way.
    orphan_sources = {VECTORS_ORPHANED: set(point_counts), **derived}
    for kind, filenames in orphan_sources.items():
        for key in sorted(filenames):
            if not _is_unwanted(statuses.get(key)) or key in in_progress:
                continue
            if not _still_orphaned(kind, key, qdrant_client, collection):
                continue
            report.add(kind, key, example_limit)
            if repair:
                if outbox.enqueue_now(key, [_ORPHAN_ACTIONS[kind]], reason="reconcile"):
                    report.repaired[kind] += 1

    # 3. Documents that claim to be finished but are not backed by their data.
    for key, status in sorted(statuses.items()):
        if status != "done":
            continue
        if point_counts.get(key, 0) == 0 and _still_missing_vectors(key, qdrant_client, collection):
            report.add(VECTORS_MISSING, key, example_limit)
            if repair and _requeue_ingestion(key, key in objects, sqs_client, main_queue_url):
                report.repaired[VECTORS_MISSING] += 1
        if key not in objects:
            report.add(S3_OBJECT_MISSING, key, example_limit)

    # 4. Files in S3 nobody knows about (after a grace period for in-flight uploads).
    cutoff = now - timedelta(seconds=settings.reconcile_grace_s)
    for key, modified in sorted(objects.items()):
        if key not in statuses and key not in in_progress and modified <= cutoff:
            if _document_status(key) is None:  # re-check: an upload may have just been claimed
                report.add(S3_UNREFERENCED, key, example_limit)

    # 5. Cleanup that gave up.
    dead = outbox.status(dead_limit=example_limit)
    report.counts[OUTBOX_DEAD] = dead["dead"]
    report.examples[OUTBOX_DEAD] = [f"{row['action']}:{row['object_key']}" for row in dead["dead_entries"]]

    report.finished_at = datetime.now(timezone.utc).isoformat()
    _publish(report)
    return report


def _still_orphaned(kind: str, key: str, qdrant_client, collection: str) -> bool:
    """Re-check one candidate against the CURRENT state (see "Races")."""
    if not _is_unwanted(_document_status(key)) or outbox.has_open_entries(key):
        return False
    if kind == VECTORS_ORPHANED:
        return count_points(qdrant_client, collection, key) > 0
    return True


def _still_missing_vectors(key: str, qdrant_client, collection: str) -> bool:
    return _document_status(key) == "done" and count_points(qdrant_client, collection, key) == 0


def _requeue_ingestion(object_key: str, source_exists: bool, sqs_client, main_queue_url: str | None) -> bool:
    """Sends the same message S3 would have sent for a new upload, so the worker
    ingests the paper again (it replaces whatever exists for that key)."""
    if not source_exists or sqs_client is None or not main_queue_url:
        return False
    body = {
        "Records": [
            {
                "eventName": "ObjectCreated:Put",
                "s3": {"bucket": {"name": settings.s3_bucket_name}, "object": {"key": object_key}},
            }
        ]
    }
    sqs_client.send_message(QueueUrl=main_queue_url, MessageBody=json.dumps(body))
    logger.warning("reconcile_requeued_ingestion", extra={"object_key": object_key})
    return True


def _publish(report: ReconcileReport) -> None:
    for kind in ALL_KINDS:
        RECONCILE_FINDINGS.labels(kind=kind).set(report.counts[kind])
    RECONCILE_LAST_SUCCESS_TIMESTAMP.set(time.time())
    RECONCILE_RUNS.labels(result="ok").inc()
    log = logger.warning if report.total_findings else logger.info
    log(
        "reconcile_finished",
        extra={"findings": report.total_findings, "counts": report.counts, "repair": report.repair, "repaired": report.repaired},
    )


def run_exclusive(**kwargs) -> ReconcileReport | None:
    """run_once, but only if no other process is reconciling right now (a
    Postgres advisory lock held on a dedicated connection for the whole run).
    Returns None when another run holds the lock."""
    engine = _get_engine(settings.app_db_url)
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        acquired = connection.execute(text("SELECT pg_try_advisory_lock(:key)"), {"key": _ADVISORY_LOCK_KEY}).scalar()
        if not acquired:
            RECONCILE_RUNS.labels(result="skipped").inc()
            logger.info("reconcile_skipped_another_run_in_progress")
            return None
        try:
            return run_once(**kwargs)
        except Exception:
            RECONCILE_RUNS.labels(result="error").inc()
            raise
        finally:
            connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": _ADVISORY_LOCK_KEY})


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    from app.dlq import get_queue_url

    load_dotenv()
    parser = argparse.ArgumentParser(prog="python -m app.reconcile", description=__doc__.split("\n\n")[0])
    parser.add_argument("--repair", action="store_true", help="enqueue cleanup / re-queue ingestion for what is safe to fix")
    parser.add_argument("--strict", action="store_true", help="exit 1 if anything is inconsistent")
    args = parser.parse_args(argv)

    sqs_client = build_sqs_client()
    report = run_exclusive(
        s3_client=build_s3_client(),
        qdrant_client=get_qdrant_client(),
        sqs_client=sqs_client,
        main_queue_url=get_queue_url(sqs_client, settings.sqs_queue_name),
        repair=args.repair,
    )
    if report is None:
        print("another reconciliation is already running", file=sys.stderr)
        return 3
    print(json.dumps(report.as_dict(), indent=2))
    return 1 if args.strict and report.total_findings else 0


if __name__ == "__main__":
    sys.exit(main())
