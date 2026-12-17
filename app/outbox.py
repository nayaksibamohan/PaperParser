"""Transactional outbox for cross-store cleanup.

The problem
-----------
One paper lives in five places: Postgres (the Document row - the source of
truth), Qdrant (chunks), S3 (the PDF), and three more Postgres tables derived
from it (extracted tables, knowledge-graph edges, dedup signatures). Deleting
or superseding a paper means touching all of them, and no transaction spans
Qdrant, S3 and Postgres. Doing the steps one after another means a crash
between two of them leaves a paper that is "deleted" in Postgres but still
searchable in Qdrant, or a dedup signature that makes a later re-upload of
the same paper get skipped as a duplicate of something that no longer exists.

The pattern
-----------
Decide in Postgres, clean up afterwards - and make the decision and the
promise of cleanup one atomic fact:

1. In the SAME transaction that deletes/supersedes the Document, insert one
   row per cleanup step into `cleanup_outbox` (`enqueue`). Either both
   commit or neither does.
2. Whoever committed tries the steps straight away (`process_pending`) so the
   common case finishes within the request.
3. Whatever fails - or never ran because the process died - is picked up by
   the background runner (`make_runner`, started by the worker and the API),
   which retries with exponential backoff and, after `outbox_max_attempts`,
   parks the entry as `dead` (visible in metrics, `python -m app.outbox
   status` and GET /admin/outbox) for a human instead of retrying forever.

Guarantees and their price
--------------------------
* At-least-once: a step can run twice (a crash after the work but before the
  row is marked done). Every step is idempotent - deleting what is already
  gone is a no-op - so this is fine.
* Concurrent runners (any number of workers and API replicas) never pick the
  same entry: entries are claimed with `FOR UPDATE SKIP LOCKED` and a lease
  (`locked_until`). A claimer that dies simply lets the lease expire.
* Eventual, not instant: until the steps finish, vectors of a deleted paper
  can still exist. The Document row is already gone, so access paths that
  start from Documents (and the group's content_version, bumped at the same
  time) no longer reach it; the reconciler (app.reconcile) is the safety net
  that proves the stores agree.
* Failures against NON-live vector indexes (a candidate being built) are not
  retried here - app.index_writer counts them and `reindex verify` repairs them.

A step is skipped (marked done, counted as `skipped`) if, when it finally
runs, a Document for that key exists in a live state again: stale cleanup must
never destroy data that is wanted.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.aws_clients import build_s3_client
from app.background import PeriodicTask
from app.config import settings
from app.db import get_session
from app.logging_config import get_logger
from app.metrics import OUTBOX_ENTRIES, OUTBOX_OLDEST_PENDING_SECONDS, OUTBOX_PROCESSED
from app.models import CleanupOutbox, Document

logger = get_logger(__name__)

ACTION_PURGE_VECTORS = "purge_vectors"
ACTION_DELETE_S3_OBJECT = "delete_s3_object"
ACTION_PURGE_TABLES = "purge_tables"
ACTION_PURGE_GRAPH = "purge_graph"
ACTION_PURGE_SIGNATURE = "purge_signature"

# Everything derived from a paper's text (what a supersede cleans: the older
# version's PDF stays in S3 - it is still the user's file).
DERIVED_ACTIONS = (ACTION_PURGE_VECTORS, ACTION_PURGE_TABLES, ACTION_PURGE_GRAPH, ACTION_PURGE_SIGNATURE)
# A delete also removes the source PDF. Vectors first, so the paper stops
# being searchable before anything else happens.
ALL_ACTIONS = (
    ACTION_PURGE_VECTORS,
    ACTION_DELETE_S3_OBJECT,
    ACTION_PURGE_TABLES,
    ACTION_PURGE_GRAPH,
    ACTION_PURGE_SIGNATURE,
)

STATUS_PENDING = "pending"
STATUS_DONE = "done"
STATUS_DEAD = "dead"

# Document statuses in which a paper is allowed to be cleaned up. Any other
# status (a Document that is queued, being processed, done, failed, or a
# duplicate) means the key is - or may again become - wanted.
_PURGEABLE_DOCUMENT_STATUSES = ("deleted", "superseded")

DONE_RETENTION = timedelta(days=7)
_PRUNE_EVERY_S = 3600.0
_LAST_ERROR_MAX_CHARS = 2000


# ---------------------------------------------------------------------------
# The steps. Each takes the object_key and must be idempotent.
# Imports are inside the functions: these modules pull in heavy dependencies
# (OpenAI client, Qdrant) that enqueueing from a request should not need.
# ---------------------------------------------------------------------------


def _purge_vectors(object_key: str) -> None:
    from app.index_writer import delete_points_for_file_everywhere
    from app.qdrant_store import get_qdrant_client

    delete_points_for_file_everywhere(get_qdrant_client(), settings.qdrant_collection, object_key)


def _delete_s3_object(object_key: str) -> None:
    # S3 delete of a missing key is a success, so this is idempotent.
    build_s3_client().delete_object(Bucket=settings.s3_bucket_name, Key=object_key)


def _purge_tables(object_key: str) -> None:
    from app.tables import delete_tables_for_paper

    delete_tables_for_paper(object_key)


def _purge_graph(object_key: str) -> None:
    from app.knowledge_graph import delete_graph_for_paper

    delete_graph_for_paper(object_key)


def _purge_signature(object_key: str) -> None:
    from app.dedup import delete_signature

    delete_signature(object_key)


HANDLERS = {
    ACTION_PURGE_VECTORS: _purge_vectors,
    ACTION_DELETE_S3_OBJECT: _delete_s3_object,
    ACTION_PURGE_TABLES: _purge_tables,
    ACTION_PURGE_GRAPH: _purge_graph,
    ACTION_PURGE_SIGNATURE: _purge_signature,
}


# ---------------------------------------------------------------------------
# Enqueue
# ---------------------------------------------------------------------------


def enqueue(session, object_key: str, actions, *, reason: str | None = None) -> int:
    """Records cleanup steps for `object_key` in the CALLER's transaction (that
    is the whole point - pass the session that changes the Document). A step
    that is already pending for this key is not duplicated. Returns the number
    of new entries."""
    inserted = 0
    for action in actions:
        if action not in HANDLERS:
            raise ValueError(f"unknown outbox action {action!r}")
        statement = (
            pg_insert(CleanupOutbox)
            .values(action=action, object_key=object_key, reason=reason, status=STATUS_PENDING)
            .on_conflict_do_nothing(
                index_elements=[CleanupOutbox.action, CleanupOutbox.object_key],
                index_where=text("status = 'pending'"),
            )
        )
        inserted += session.execute(statement).rowcount or 0
    return inserted


def enqueue_now(object_key: str, actions, *, reason: str | None = None) -> int:
    """enqueue() in its own transaction - for callers (the reconciler) that
    are not changing a Document."""
    with get_session() as session:
        return enqueue(session, object_key, actions, reason=reason)


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

_CLAIM_SQL = text(
    """
    UPDATE cleanup_outbox
       SET locked_until = now() + :lease_s * interval '1 second',
           attempts = attempts + 1
     WHERE id IN (
            SELECT id FROM cleanup_outbox
             WHERE status = 'pending'
               AND available_at <= now()
               AND (locked_until IS NULL OR locked_until <= now())
               AND (CAST(:object_key AS text) IS NULL OR object_key = CAST(:object_key AS text))
             ORDER BY id
             LIMIT :limit
               FOR UPDATE SKIP LOCKED
           )
    RETURNING id, action, object_key, attempts
    """
)


@dataclass
class ClaimedEntry:
    id: int
    action: str
    object_key: str
    attempts: int


@dataclass
class ProcessResult:
    claimed: int = 0
    done: int = 0
    retried: int = 0
    dead: int = 0
    skipped: int = 0

    def __iadd__(self, other: "ProcessResult") -> "ProcessResult":
        for name in ("claimed", "done", "retried", "dead", "skipped"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        return self


def claim(limit: int, *, object_key: str | None = None, lease_s: int | None = None) -> list[ClaimedEntry]:
    """Atomically takes up to `limit` due entries, hiding them from other
    runners for `lease_s` seconds. Counts the attempt immediately, so a runner
    that dies mid-step still consumes one."""
    with get_session() as session:
        rows = session.execute(
            _CLAIM_SQL,
            {"limit": limit, "object_key": object_key, "lease_s": lease_s or settings.outbox_lease_s},
        ).all()
    return sorted((ClaimedEntry(*row) for row in rows), key=lambda e: e.id)


def _has_live_document(object_key: str) -> bool:
    with get_session() as session:
        status = session.execute(select(Document.status).where(Document.object_key == object_key)).scalar_one_or_none()
    return status is not None and status not in _PURGEABLE_DOCUMENT_STATUSES


def _finish(entry_id: int, *, status: str, error: str | None = None, retry_in_s: float | None = None) -> None:
    values: dict = {"locked_until": None, "last_error": error[:_LAST_ERROR_MAX_CHARS] if error else None}
    if status == STATUS_DONE:
        values.update(status=STATUS_DONE, completed_at=func.now())
    elif status == STATUS_DEAD:
        values.update(status=STATUS_DEAD)
    else:  # back to pending, later
        values.update(available_at=func.now() + timedelta(seconds=retry_in_s or 0))
    with get_session() as session:
        session.query(CleanupOutbox).filter(CleanupOutbox.id == entry_id).update(values, synchronize_session=False)


def backoff_s(attempts: int) -> float:
    """Delay before the next try: base * 2**(attempts - 1), capped."""
    return float(min(settings.outbox_backoff_base_s * (2 ** max(0, attempts - 1)), settings.outbox_backoff_max_s))


def _run_entry(entry: ClaimedEntry) -> str:
    """Runs one claimed entry and records the outcome. Returns done|skipped|retry|dead."""
    handler = HANDLERS.get(entry.action)
    try:
        if handler is None:
            raise LookupError(f"unknown outbox action {entry.action!r}")
        if _has_live_document(entry.object_key):
            _finish(entry.id, status=STATUS_DONE, error="skipped: a live Document exists for this key")
            logger.warning(
                "outbox_entry_skipped_live_document", extra={"action": entry.action, "object_key": entry.object_key}
            )
            return "skipped"
        handler(entry.object_key)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, LookupError) or entry.attempts >= settings.outbox_max_attempts:
            _finish(entry.id, status=STATUS_DEAD, error=error)
            logger.error(
                "outbox_entry_dead",
                extra={"action": entry.action, "object_key": entry.object_key, "attempts": entry.attempts, "error": error},
            )
            return "dead"
        delay = backoff_s(entry.attempts)
        _finish(entry.id, status=STATUS_PENDING, error=error, retry_in_s=delay)
        logger.warning(
            "outbox_entry_failed_will_retry",
            extra={
                "action": entry.action,
                "object_key": entry.object_key,
                "attempts": entry.attempts,
                "retry_in_s": delay,
                "error": error,
            },
        )
        return "retry"
    _finish(entry.id, status=STATUS_DONE)
    logger.info("outbox_entry_done", extra={"action": entry.action, "object_key": entry.object_key})
    return "done"


_OUTCOME_FIELD = {"done": "done", "skipped": "skipped", "retry": "retried", "dead": "dead"}


def process_pending(limit: int | None = None, *, object_key: str | None = None) -> ProcessResult:
    """Claims and runs due entries (all of them for `object_key`, if given).
    A failing step never stops the others. Raises only if Postgres itself is
    unreachable."""
    result = ProcessResult()
    entries = claim(limit or settings.outbox_batch_size, object_key=object_key)
    result.claimed = len(entries)
    for entry in entries:
        outcome = _run_entry(entry)
        OUTBOX_PROCESSED.labels(action=entry.action, result=outcome).inc()
        counter = _OUTCOME_FIELD[outcome]
        setattr(result, counter, getattr(result, counter) + 1)
    return result


def drain(*, object_key: str | None = None, max_rounds: int = 50) -> ProcessResult:
    """Keeps processing until nothing is due (or max_rounds) - for the CLI
    and tests."""
    total = ProcessResult()
    for _ in range(max_rounds):
        round_result = process_pending(object_key=object_key)
        total += round_result
        if round_result.claimed == 0:
            break
    return total


# ---------------------------------------------------------------------------
# Inspection / operations
# ---------------------------------------------------------------------------


def open_object_keys(statuses: tuple[str, ...] = (STATUS_PENDING, STATUS_DEAD)) -> set[str]:
    """Keys with cleanup still owed (or stuck). The reconciler excludes these:
    their leftovers are expected, not orphans."""
    with get_session() as session:
        return set(session.execute(select(CleanupOutbox.object_key).where(CleanupOutbox.status.in_(statuses))).scalars())


def has_open_entries(object_key: str, statuses: tuple[str, ...] = (STATUS_PENDING, STATUS_DEAD)) -> bool:
    with get_session() as session:
        return (
            session.execute(
                select(CleanupOutbox.id)
                .where(CleanupOutbox.object_key == object_key, CleanupOutbox.status.in_(statuses))
                .limit(1)
            ).first()
            is not None
        )


def status(dead_limit: int = 50) -> dict:
    with get_session() as session:
        counts = dict(session.execute(select(CleanupOutbox.status, func.count()).group_by(CleanupOutbox.status)).all())
        oldest = session.execute(
            select(func.min(CleanupOutbox.created_at)).where(CleanupOutbox.status == STATUS_PENDING)
        ).scalar_one_or_none()
        dead = session.execute(
            select(CleanupOutbox)
            .where(CleanupOutbox.status == STATUS_DEAD)
            .order_by(CleanupOutbox.id.desc())
            .limit(dead_limit)
        ).scalars().all()
        dead_rows = [
            {
                "id": row.id,
                "action": row.action,
                "object_key": row.object_key,
                "attempts": row.attempts,
                "last_error": row.last_error,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in dead
        ]
    age = (datetime.now(timezone.utc) - oldest).total_seconds() if oldest is not None else 0.0
    return {
        "pending": int(counts.get(STATUS_PENDING, 0)),
        "dead": int(counts.get(STATUS_DEAD, 0)),
        "done": int(counts.get(STATUS_DONE, 0)),
        "oldest_pending_seconds": max(0.0, age),
        "dead_entries": dead_rows,
    }


def refresh_gauges() -> dict:
    snapshot = status(dead_limit=0)
    OUTBOX_ENTRIES.labels(status=STATUS_PENDING).set(snapshot["pending"])
    OUTBOX_ENTRIES.labels(status=STATUS_DEAD).set(snapshot["dead"])
    OUTBOX_OLDEST_PENDING_SECONDS.set(snapshot["oldest_pending_seconds"])
    return snapshot


def retry_dead(object_key: str | None = None) -> int:
    """Puts dead entries back in the queue with a fresh attempt budget (after
    whatever broke them was fixed). Returns how many."""
    with get_session() as session:
        query = session.query(CleanupOutbox).filter(CleanupOutbox.status == STATUS_DEAD)
        if object_key is not None:
            query = query.filter(CleanupOutbox.object_key == object_key)
        # A dead entry may share (action, key) with a newer pending one; leave
        # those dead rather than violating the one-pending-per-step rule.
        pending = select(CleanupOutbox.action, CleanupOutbox.object_key).where(CleanupOutbox.status == STATUS_PENDING)
        revived = 0
        for row in query.all():
            if session.execute(
                pending.where(CleanupOutbox.action == row.action, CleanupOutbox.object_key == row.object_key)
            ).first():
                continue
            row.status = STATUS_PENDING
            row.attempts = 0
            row.available_at = func.now()
            row.locked_until = None
            revived += 1
            session.flush()
    return revived


def prune_done(older_than: timedelta = DONE_RETENTION) -> int:
    cutoff = datetime.now(timezone.utc) - older_than
    with get_session() as session:
        return session.query(CleanupOutbox).filter(
            CleanupOutbox.status == STATUS_DONE, CleanupOutbox.completed_at < cutoff
        ).delete(synchronize_session=False)


# ---------------------------------------------------------------------------
# Background runner
# ---------------------------------------------------------------------------

_last_prune = 0.0


def run_cycle() -> ProcessResult:
    """One runner tick: apply what is due, refresh the gauges, and now and
    then drop old finished rows."""
    global _last_prune
    result = ProcessResult()
    # Several batches per tick when there is a backlog, bounded so a tick
    # always returns.
    for _ in range(10):
        batch = process_pending()
        result += batch
        if batch.claimed < settings.outbox_batch_size:
            break
    refresh_gauges()
    if time.monotonic() - _last_prune >= _PRUNE_EVERY_S:
        _last_prune = time.monotonic()
        pruned = prune_done()
        if pruned:
            logger.info("outbox_pruned", extra={"deleted": pruned})
    return result


def make_runner() -> PeriodicTask:
    return PeriodicTask("outbox", settings.outbox_poll_interval_s, run_cycle, run_immediately=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.outbox", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="counts, oldest pending age, and the dead entries")
    sub.add_parser("run", help="apply everything that is due, once, then exit")
    p = sub.add_parser("retry-dead", help="give dead entries a fresh attempt budget")
    p.add_argument("--object-key", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv()
    args = build_parser().parse_args(argv)
    if args.command == "status":
        print(json.dumps(status(), indent=2))
    elif args.command == "run":
        print(json.dumps(asdict(drain()), indent=2))
    else:
        print(json.dumps({"revived": retry_dead(args.object_key)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
