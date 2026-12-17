"""app.outbox: the transactional cleanup outbox (real Postgres)."""

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from app import outbox
from app.config import settings
from app.db import _get_engine, get_session
from app.doc_status import (
    STATUS_DONE,
    create_document,
    delete_document_and_events,
    get_document,
    mark_superseded,
    update_status,
)
from app.document_groups import create_document_group
from app.metrics import OUTBOX_ENTRIES
from app.models import CleanupOutbox
from tests.conftest import reset_app_db


@pytest.fixture(autouse=True)
def _clean_db():
    reset_app_db()


@pytest.fixture
def calls(monkeypatch):
    """Replaces every step with a recorder; returns {action: [object_key, ...]}."""
    recorded: dict[str, list[str]] = {action: [] for action in outbox.ALL_ACTIONS}
    for action in outbox.ALL_ACTIONS:
        monkeypatch.setitem(outbox.HANDLERS, action, lambda key, action=action: recorded[action].append(key))
    return recorded


def _rows(**filters):
    with get_session() as session:
        query = session.query(CleanupOutbox)
        for name, value in filters.items():
            query = query.filter(getattr(CleanupOutbox, name) == value)
        rows = query.order_by(CleanupOutbox.id).all()
        for row in rows:
            session.expunge(row)
        return rows


def _make_due() -> None:
    """Skip the retry backoff and any lease, as if time had passed."""
    with get_session() as session:
        session.query(CleanupOutbox).update({"available_at": CleanupOutbox.created_at, "locked_until": None})


def _document(key="a.pdf", status=None):
    group = create_document_group(f"g-{key}", None, None, created_by="user-1")
    document = create_document(key, key, "user-1", document_group_id=group.id)
    if status:
        update_status(key, status)
    return document


# --------------------------------------------------------------------------- enqueue


def test_enqueue_is_idempotent_while_a_step_is_pending():
    assert outbox.enqueue_now("a.pdf", outbox.ALL_ACTIONS) == len(outbox.ALL_ACTIONS)
    assert outbox.enqueue_now("a.pdf", outbox.ALL_ACTIONS) == 0
    assert len(_rows(object_key="a.pdf")) == len(outbox.ALL_ACTIONS)


def test_a_finished_step_can_be_enqueued_again(calls):
    outbox.enqueue_now("a.pdf", [outbox.ACTION_PURGE_VECTORS])
    outbox.drain()
    assert outbox.enqueue_now("a.pdf", [outbox.ACTION_PURGE_VECTORS]) == 1
    assert [r.status for r in _rows(object_key="a.pdf")] == ["done", "pending"]


def test_unknown_actions_are_rejected():
    with pytest.raises(ValueError):
        outbox.enqueue_now("a.pdf", ["format_disk"])


def test_enqueue_is_part_of_the_callers_transaction():
    with pytest.raises(RuntimeError):
        with get_session() as session:
            outbox.enqueue(session, "a.pdf", outbox.ALL_ACTIONS)
            raise RuntimeError("the delete failed afterwards")
    assert _rows() == []


# --------------------------------------------------------------------------- atomicity with the Document change


def test_deleting_a_document_records_the_cleanup_in_the_same_transaction():
    document = _document("a.pdf", STATUS_DONE)

    delete_document_and_events(document.id, purge_actions=outbox.ALL_ACTIONS, reason="deleted")

    assert get_document(document.id) is None
    rows = _rows(object_key="a.pdf")
    assert {r.action for r in rows} == set(outbox.ALL_ACTIONS)
    assert {r.reason for r in rows} == {"deleted"} and {r.status for r in rows} == {"pending"}


def test_deleting_without_purge_actions_owes_nothing():
    document = _document("a.pdf", STATUS_DONE)
    delete_document_and_events(document.id)
    assert _rows() == []


def test_superseding_records_the_derived_cleanup_but_keeps_the_pdf():
    old = _document("old.pdf", STATUS_DONE)
    new = _document("new.pdf")

    mark_superseded("old.pdf", superseded_by_document_id=new.id, purge_actions=outbox.DERIVED_ACTIONS)

    assert get_document(old.id).status == "superseded"
    actions = {r.action for r in _rows(object_key="old.pdf")}
    assert actions == set(outbox.DERIVED_ACTIONS) and outbox.ACTION_DELETE_S3_OBJECT not in actions


def test_superseding_an_unknown_paper_enqueues_nothing():
    assert mark_superseded("ghost.pdf", superseded_by_document_id="x", purge_actions=outbox.DERIVED_ACTIONS) is None
    assert _rows() == []


# --------------------------------------------------------------------------- processing


def test_process_runs_each_step_once_and_marks_it_done(calls):
    outbox.enqueue_now("a.pdf", outbox.ALL_ACTIONS)

    result = outbox.process_pending()

    assert (result.claimed, result.done, result.retried, result.dead) == (5, 5, 0, 0)
    assert all(keys == ["a.pdf"] for keys in calls.values())
    rows = _rows(object_key="a.pdf")
    assert {r.status for r in rows} == {"done"} and all(r.completed_at and r.attempts == 1 for r in rows)
    assert outbox.process_pending().claimed == 0  # nothing runs twice


def test_process_can_be_limited_to_one_paper(calls):
    outbox.enqueue_now("a.pdf", [outbox.ACTION_PURGE_VECTORS])
    outbox.enqueue_now("b.pdf", [outbox.ACTION_PURGE_VECTORS])

    outbox.process_pending(object_key="b.pdf")

    assert calls[outbox.ACTION_PURGE_VECTORS] == ["b.pdf"]


def test_a_failing_step_is_retried_with_backoff_and_does_not_block_the_others(calls, monkeypatch):
    def broken(key):
        raise ConnectionError("qdrant down")

    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_VECTORS, broken)
    outbox.enqueue_now("a.pdf", outbox.ALL_ACTIONS)

    result = outbox.process_pending()

    assert (result.done, result.retried) == (4, 1)
    failed = _rows(action=outbox.ACTION_PURGE_VECTORS)[0]
    assert failed.status == "pending" and failed.attempts == 1 and "qdrant down" in failed.last_error
    assert failed.available_at > datetime.now(timezone.utc)  # not retried immediately
    assert outbox.process_pending().claimed == 0

    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_VECTORS, lambda key: calls[outbox.ACTION_PURGE_VECTORS].append(key))
    _make_due()
    assert outbox.process_pending().done == 1
    assert _rows(action=outbox.ACTION_PURGE_VECTORS)[0].status == "done"


def test_backoff_doubles_and_is_capped():
    base, cap = settings.outbox_backoff_base_s, settings.outbox_backoff_max_s
    assert outbox.backoff_s(1) == base and outbox.backoff_s(2) == base * 2
    assert outbox.backoff_s(100) == cap


def test_a_step_that_keeps_failing_is_parked_as_dead_and_can_be_revived(calls, monkeypatch):
    monkeypatch.setattr(outbox, "settings", dataclasses.replace(settings, outbox_max_attempts=2))
    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_GRAPH, lambda key: (_ for _ in ()).throw(RuntimeError("bad")))
    outbox.enqueue_now("a.pdf", [outbox.ACTION_PURGE_GRAPH])

    assert outbox.process_pending().retried == 1
    _make_due()
    assert outbox.process_pending().dead == 1

    dead = _rows()[0]
    assert dead.status == "dead" and dead.attempts == 2
    assert outbox.status()["dead"] == 1 and outbox.status()["dead_entries"][0]["object_key"] == "a.pdf"
    _make_due()
    assert outbox.process_pending().claimed == 0  # dead entries are not retried on their own

    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_GRAPH, lambda key: calls[outbox.ACTION_PURGE_GRAPH].append(key))
    assert outbox.retry_dead() == 1
    assert outbox.drain().done == 1
    assert _rows()[0].status == "done" and calls[outbox.ACTION_PURGE_GRAPH] == ["a.pdf"]


def test_stale_cleanup_never_destroys_a_paper_that_is_wanted_again(calls):
    _document("a.pdf", STATUS_DONE)  # a live Document exists for the key
    outbox.enqueue_now("a.pdf", [outbox.ACTION_PURGE_VECTORS])

    result = outbox.process_pending()

    assert result.skipped == 1 and calls[outbox.ACTION_PURGE_VECTORS] == []
    row = _rows()[0]
    assert row.status == "done" and row.last_error.startswith("skipped")


def test_a_superseded_or_missing_document_is_purgeable(calls):
    old = _document("old.pdf", STATUS_DONE)
    new = _document("new.pdf")
    mark_superseded("old.pdf", superseded_by_document_id=new.id, purge_actions=[outbox.ACTION_PURGE_TABLES])
    outbox.enqueue_now("never-had-a-row.pdf", [outbox.ACTION_PURGE_TABLES])

    assert outbox.process_pending().done == 2
    assert sorted(calls[outbox.ACTION_PURGE_TABLES]) == ["never-had-a-row.pdf", "old.pdf"]


def test_an_unknown_action_already_in_the_table_is_parked_not_retried_forever():
    with get_session() as session:
        session.add(CleanupOutbox(action="from_the_future", object_key="a.pdf", status="pending"))

    assert outbox.process_pending().dead == 1
    assert _rows()[0].status == "dead"


# --------------------------------------------------------------------------- concurrency


def test_claimed_entries_are_leased_so_two_runners_never_share_one(calls):
    outbox.enqueue_now("a.pdf", [outbox.ACTION_PURGE_VECTORS])

    first = outbox.claim(10)
    second = outbox.claim(10)

    assert len(first) == 1 and first[0].attempts == 1
    assert second == []

    # The first runner died: its lease expires and another runner takes over.
    with get_session() as session:
        session.query(CleanupOutbox).update({"locked_until": datetime.now(timezone.utc) - timedelta(seconds=1)})
    again = outbox.claim(10)
    assert len(again) == 1 and again[0].attempts == 2


def test_rows_locked_by_another_transaction_are_skipped_not_waited_for():
    outbox.enqueue_now("a.pdf", [outbox.ACTION_PURGE_VECTORS])
    engine = _get_engine(settings.app_db_url)

    with engine.connect() as other_runner:
        other_runner.execute(text("SELECT id FROM cleanup_outbox FOR UPDATE"))  # holds the row lock
        assert outbox.claim(10) == []  # returns immediately instead of blocking
        other_runner.rollback()

    assert len(outbox.claim(10)) == 1


# --------------------------------------------------------------------------- inspection / housekeeping


def test_open_keys_status_and_gauges(calls, monkeypatch):
    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_GRAPH, lambda key: (_ for _ in ()).throw(RuntimeError("bad")))
    outbox.enqueue_now("a.pdf", [outbox.ACTION_PURGE_VECTORS])
    outbox.enqueue_now("b.pdf", [outbox.ACTION_PURGE_GRAPH])

    assert outbox.open_object_keys() == {"a.pdf", "b.pdf"}
    assert outbox.has_open_entries("a.pdf") and not outbox.has_open_entries("c.pdf")

    outbox.process_pending(object_key="a.pdf")
    assert outbox.open_object_keys() == {"b.pdf"}

    snapshot = outbox.refresh_gauges()
    assert snapshot["pending"] == 1 and snapshot["done"] == 1 and snapshot["oldest_pending_seconds"] >= 0
    assert OUTBOX_ENTRIES.labels(status="pending")._value.get() == 1


def test_run_cycle_applies_what_is_due_and_prunes_old_finished_rows(calls):
    outbox.enqueue_now("a.pdf", outbox.ALL_ACTIONS)
    outbox.enqueue_now("old.pdf", [outbox.ACTION_PURGE_VECTORS])
    outbox.process_pending(object_key="old.pdf")
    with get_session() as session:
        session.query(CleanupOutbox).filter(CleanupOutbox.object_key == "old.pdf").update(
            {"completed_at": datetime.now(timezone.utc) - timedelta(days=30)}
        )

    result = outbox.run_cycle()

    assert result.done == len(outbox.ALL_ACTIONS)
    assert _rows(object_key="old.pdf") == []  # pruned
    assert len(_rows(object_key="a.pdf")) == len(outbox.ALL_ACTIONS)  # recent ones kept for audit


def test_the_default_steps_exist_for_every_action():
    assert set(outbox.HANDLERS) == set(outbox.ALL_ACTIONS)
