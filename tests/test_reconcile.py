"""app.reconcile: finding (and optionally repairing) drift between Postgres,
Qdrant and S3. Real Postgres, in-memory Qdrant, fake S3/SQS."""

import json
import threading
from datetime import datetime, timedelta, timezone

import pytest

from app import outbox, reconcile
from app.config import settings
from app.db import get_session
from app.doc_status import STATUS_DONE, update_status
from app.metrics import RECONCILE_FINDINGS
from app.models import CleanupOutbox, KnowledgeGraphEdge
from tests.vector_helpers import ingest, make_document, make_group, points_by_file

OLD = datetime.now(timezone.utc) - timedelta(days=2)


class FakeS3:
    def __init__(self, objects=None):
        self.objects = dict(objects or {})

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        outer = self

        class Paginator:
            def paginate(self, Bucket):
                yield {"Contents": [{"Key": k, "LastModified": v} for k, v in outer.objects.items()]}

        return Paginator()


class FakeSqs:
    def __init__(self):
        self.sent = []

    def send_message(self, QueueUrl, MessageBody):
        self.sent.append((QueueUrl, json.loads(MessageBody)))


@pytest.fixture
def env(vector_env, monkeypatch):
    # Cleanup steps that would touch real S3/Qdrant are replaced by recorders;
    # reconcile only has to decide WHAT is owed, outbox tests cover doing it.
    done = []
    for action in outbox.ALL_ACTIONS:
        monkeypatch.setitem(outbox.HANDLERS, action, lambda key, action=action: done.append((action, key)))
    vector_env.cleanup_calls = done
    from app import index_registry

    index_registry.bootstrap_serving_index(vector_env.client)
    return vector_env


def _run(env, s3=None, sqs=None, **kwargs):
    return reconcile.run_once(
        s3_client=s3 or FakeS3(),
        qdrant_client=env.client,
        sqs_client=sqs,
        main_queue_url="q-main" if sqs else None,
        collection=env.alias,
        **kwargs,
    )


def _orphaned_vectors(env, key="ghost.pdf"):
    """Vectors in Qdrant for a paper whose Document is deleted (the state a
    crash between "delete the row" and "delete the vectors" used to leave)."""
    ingest(env, key, make_group(f"g-{key}").id, ["alpha", "beta"])
    update_status(key, "deleted")
    return key


def _finished_paper(env, key="a.pdf"):
    group = make_group(f"g-{key}")
    ingest(env, key, group.id, ["alpha beta", "gamma delta"])
    update_status(key, STATUS_DONE)
    return key


def _outbox_rows():
    with get_session() as session:
        rows = session.query(CleanupOutbox).order_by(CleanupOutbox.id).all()
        return [(r.action, r.object_key, r.status, r.reason) for r in rows]


def test_a_consistent_system_reports_nothing(env):
    key = _finished_paper(env)

    report = _run(env, FakeS3({key: OLD}))

    assert report.total_findings == 0
    assert all(count == 0 for count in report.counts.values())
    assert RECONCILE_FINDINGS.labels(kind=reconcile.VECTORS_ORPHANED)._value.get() == 0


def test_vectors_without_a_wanted_document_are_orphans_and_reporting_changes_nothing(env):
    _orphaned_vectors(env)

    report = _run(env)

    assert report.counts[reconcile.VECTORS_ORPHANED] == 1
    assert report.examples[reconcile.VECTORS_ORPHANED] == ["ghost.pdf"]
    assert _outbox_rows() == [] and points_by_file(env.client, env.alias) == {"ghost.pdf": 2}


def test_repair_enqueues_the_missing_cleanup_and_the_outbox_finishes_it(env):
    _orphaned_vectors(env)

    report = _run(env, repair=True)

    assert report.repaired[reconcile.VECTORS_ORPHANED] == 1
    assert _outbox_rows() == [(outbox.ACTION_PURGE_VECTORS, "ghost.pdf", "pending", "reconcile")]
    # A second run does not enqueue the same step again while it is open.
    again = _run(env, repair=True)
    assert again.total_findings == 0 and len(_outbox_rows()) == 1
    outbox.drain()
    assert env.cleanup_calls == [(outbox.ACTION_PURGE_VECTORS, "ghost.pdf")]


def test_a_superseded_paper_whose_cleanup_is_already_owed_is_not_flagged(env):
    group = make_group("g")
    ingest(env, "old.pdf", group.id, ["alpha"])
    new = make_document("new.pdf", group.id)
    from app.doc_status import mark_superseded

    mark_superseded("old.pdf", superseded_by_document_id=new.id, purge_actions=outbox.DERIVED_ACTIONS)

    report = _run(env)

    assert report.counts[reconcile.VECTORS_ORPHANED] == 0  # the outbox owns this cleanup
    outbox.drain()
    # Once the outbox has done its (here: recorded) work and the vectors are
    # still there, that is a real inconsistency and is reported.
    assert _run(env).counts[reconcile.VECTORS_ORPHANED] == 1


def test_a_live_document_is_never_reported_as_an_orphan(env):
    key = _finished_paper(env)
    update_status(key, "processing")

    assert _run(env).total_findings == 0


def test_derived_rows_for_a_paper_nobody_wants_are_orphans(env):
    with get_session() as session:
        session.add(KnowledgeGraphEdge(filename="gone.pdf", relation="uses", target_entity="BERT"))

    report = _run(env, repair=True)

    assert report.counts[reconcile.GRAPH_ORPHANED] == 1
    assert _outbox_rows() == [(outbox.ACTION_PURGE_GRAPH, "gone.pdf", "pending", "reconcile")]


def test_a_finished_paper_without_vectors_is_requeued_for_ingestion(env):
    group = make_group("g")
    make_document("lost.pdf", group.id)
    update_status("lost.pdf", STATUS_DONE)
    sqs = FakeSqs()

    report = _run(env, FakeS3({"lost.pdf": OLD}), sqs=sqs, repair=True)

    assert report.counts[reconcile.VECTORS_MISSING] == 1 and report.repaired[reconcile.VECTORS_MISSING] == 1
    queue, body = sqs.sent[0]
    assert queue == "q-main"
    record = body["Records"][0]
    assert record["eventName"] == "ObjectCreated:Put" and record["s3"]["object"]["key"] == "lost.pdf"


def test_missing_vectors_are_not_repaired_when_the_pdf_is_gone_too(env):
    group = make_group("g")
    make_document("lost.pdf", group.id)
    update_status("lost.pdf", STATUS_DONE)
    sqs = FakeSqs()

    report = _run(env, FakeS3(), sqs=sqs, repair=True)

    assert report.counts[reconcile.VECTORS_MISSING] == 1 and report.counts[reconcile.S3_OBJECT_MISSING] == 1
    assert report.repaired[reconcile.VECTORS_MISSING] == 0 and sqs.sent == []


def test_a_pdf_in_s3_with_no_document_is_reported_after_the_grace_period_only(env):
    fresh = datetime.now(timezone.utc) - timedelta(seconds=5)
    s3 = FakeS3({"old-stray.pdf": OLD, "just-uploaded.pdf": fresh})

    report = _run(env, s3)

    assert report.examples[reconcile.S3_UNREFERENCED] == ["old-stray.pdf"]


def test_dead_outbox_entries_are_surfaced(env, monkeypatch):
    import dataclasses

    monkeypatch.setattr(outbox, "settings", dataclasses.replace(settings, outbox_max_attempts=1))
    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_GRAPH, lambda key: (_ for _ in ()).throw(RuntimeError("x")))
    outbox.enqueue_now("a.pdf", [outbox.ACTION_PURGE_GRAPH])
    outbox.process_pending()

    report = _run(env)

    assert report.counts[reconcile.OUTBOX_DEAD] == 1
    assert report.examples[reconcile.OUTBOX_DEAD] == [f"{outbox.ACTION_PURGE_GRAPH}:a.pdf"]


def test_gauges_follow_the_latest_run(env):
    _orphaned_vectors(env)
    _run(env)
    assert RECONCILE_FINDINGS.labels(kind=reconcile.VECTORS_ORPHANED)._value.get() == 1
    outbox.enqueue_now("ghost.pdf", [outbox.ACTION_PURGE_VECTORS])  # now owed
    _run(env)
    assert RECONCILE_FINDINGS.labels(kind=reconcile.VECTORS_ORPHANED)._value.get() == 0


def test_only_one_reconciler_runs_at_a_time(env):
    started, release = threading.Event(), threading.Event()
    results = {}

    def slow_run_once(**kwargs):
        started.set()
        release.wait(5)
        return "first"

    original = reconcile.run_once
    reconcile.run_once = slow_run_once
    try:
        thread = threading.Thread(target=lambda: results.update(first=reconcile.run_exclusive()))
        thread.start()
        assert started.wait(5)
        assert reconcile.run_exclusive() is None  # the lock is held by the first run
        release.set()
        thread.join(5)
    finally:
        reconcile.run_once = original

    assert results["first"] == "first"
    assert reconcile.run_exclusive(
        s3_client=FakeS3(), qdrant_client=env.client, collection=env.alias
    ).total_findings == 0  # lock was released


def test_the_cli_exits_nonzero_in_strict_mode_only_when_something_is_wrong(env, monkeypatch, capsys):
    import app.dlq as dlq_module

    monkeypatch.setattr(reconcile, "build_s3_client", lambda: FakeS3())
    monkeypatch.setattr(reconcile, "build_sqs_client", lambda: FakeSqs())
    monkeypatch.setattr(reconcile, "get_qdrant_client", lambda: env.client)
    monkeypatch.setattr(dlq_module, "get_queue_url", lambda sqs, name: "q-main")
    _orphaned_vectors(env)

    import dataclasses

    monkeypatch.setattr(reconcile, "settings", dataclasses.replace(settings, qdrant_collection=env.alias))
    assert reconcile.main(["--strict"]) == 1
    assert json.loads(capsys.readouterr().out)["counts"][reconcile.VECTORS_ORPHANED] == 1
    assert reconcile.main([]) == 0
