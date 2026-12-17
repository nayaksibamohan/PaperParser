"""Covers worker.py's _maybe_supersede_prior_version / _handle_duplicate:
a near-duplicate upload (app.dedup) in the same Document Group as an
existing document is treated as a new version of that paper, and the older
version is retired rather than left coexisting in the index forever.
"""

import pytest

# worker.py imports app.pdf_pipeline, which requires the (heavy, optional in
# this dev environment) marker-pdf package - skip cleanly rather than
# failing test collection for the whole suite if it isn't installed.
worker = pytest.importorskip("worker")
from app import outbox
from app.dedup import DuplicateInfo
from app.doc_status import STATUS_DONE, STATUS_SUPERSEDED, create_document, get_document, update_status
from app.document_groups import create_document_group
from tests.conftest import reset_app_db


def _stub_find_duplicate(monkeypatch, duplicate: DuplicateInfo | None):
    monkeypatch.setattr(worker, "claim_signature_or_find_duplicate", lambda filename, text: duplicate)


def _stub_cleanup_calls(monkeypatch):
    calls = {"qdrant": [], "tables": [], "graph": [], "signature": []}
    monkeypatch.setattr(worker, "get_qdrant_client", lambda: object())
    monkeypatch.setattr(
        worker, "delete_points_for_file_everywhere", lambda client, collection, filename: calls["qdrant"].append(filename)
    )
    monkeypatch.setattr(worker, "delete_tables_for_paper", lambda filename: calls["tables"].append(filename))
    monkeypatch.setattr(worker, "delete_graph_for_paper", lambda filename: calls["graph"].append(filename))
    monkeypatch.setattr(worker, "delete_signature", lambda filename: calls["signature"].append(filename))
    # A superseded version is cleaned up through the outbox (app.outbox), whose
    # steps are looked up in HANDLERS at run time.
    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_VECTORS, lambda key: calls["qdrant"].append(key))
    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_TABLES, lambda key: calls["tables"].append(key))
    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_GRAPH, lambda key: calls["graph"].append(key))
    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_SIGNATURE, lambda key: calls["signature"].append(key))
    return calls


def test_near_duplicate_in_same_group_supersedes_the_old_version(monkeypatch):
    reset_app_db()
    calls = _stub_cleanup_calls(monkeypatch)
    group = create_document_group("shared", None, None, created_by="user-1")

    old = create_document("paper_v1.pdf", "paper.pdf", "user-1", document_group_id=group.id)
    update_status("paper_v1.pdf", STATUS_DONE)
    new = create_document("paper_v2.pdf", "paper.pdf", "user-1", document_group_id=group.id)

    _stub_find_duplicate(monkeypatch, DuplicateInfo(matched_filename="paper_v1.pdf", similarity=0.95, exact=False))

    result = worker._handle_duplicate("paper_v2.pdf", "revised paper text")

    assert result is None  # not skipped - the new version is still indexed
    refreshed_old = get_document(old.id)
    assert refreshed_old.status == STATUS_SUPERSEDED
    assert refreshed_old.superseded_by_document_id == new.id
    assert calls["qdrant"] == ["paper_v1.pdf"]
    assert calls["tables"] == ["paper_v1.pdf"]
    assert calls["graph"] == ["paper_v1.pdf"]
    assert calls["signature"] == ["paper_v1.pdf"]


def test_superseding_survives_a_failing_cleanup_step(monkeypatch):
    """The 'superseded' status and the cleanup it owes commit together, so a
    cleanup step that fails (Qdrant down) leaves the owed work queued instead
    of leaving a retired paper silently searchable forever."""
    reset_app_db()
    calls = _stub_cleanup_calls(monkeypatch)

    def qdrant_down(key):
        raise ConnectionError("qdrant down")

    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_VECTORS, qdrant_down)
    group = create_document_group("shared", None, None, created_by="user-1")
    old = create_document("paper_v1.pdf", "paper.pdf", "user-1", document_group_id=group.id)
    update_status("paper_v1.pdf", STATUS_DONE)
    new = create_document("paper_v2.pdf", "paper.pdf", "user-1", document_group_id=group.id)
    _stub_find_duplicate(monkeypatch, DuplicateInfo(matched_filename="paper_v1.pdf", similarity=0.95, exact=False))

    assert worker._handle_duplicate("paper_v2.pdf", "revised paper text") is None

    assert get_document(old.id).status == STATUS_SUPERSEDED
    assert get_document(old.id).superseded_by_document_id == new.id
    assert calls["tables"] == ["paper_v1.pdf"]  # independent steps still ran
    pending = outbox.status()
    assert pending["pending"] == 1  # the vector purge is still owed


def test_near_duplicate_across_different_groups_is_not_superseded(monkeypatch):
    """A near-duplicate match must never retire content across a Document
    Group boundary the new upload's caller doesn't control."""
    reset_app_db()
    calls = _stub_cleanup_calls(monkeypatch)
    group_a = create_document_group("group-a", None, None, created_by="user-1")
    group_b = create_document_group("group-b", None, None, created_by="user-2")

    old = create_document("paper_v1.pdf", "paper.pdf", "user-1", document_group_id=group_a.id)
    update_status("paper_v1.pdf", STATUS_DONE)
    create_document("paper_v2.pdf", "paper.pdf", "user-2", document_group_id=group_b.id)

    _stub_find_duplicate(monkeypatch, DuplicateInfo(matched_filename="paper_v1.pdf", similarity=0.95, exact=False))

    result = worker._handle_duplicate("paper_v2.pdf", "revised paper text")

    assert result is None
    assert get_document(old.id).status == STATUS_DONE  # unchanged
    assert calls["qdrant"] == []
    assert calls["tables"] == []
    assert calls["graph"] == []


def test_exact_duplicate_is_still_skipped_not_superseded(monkeypatch):
    reset_app_db()
    calls = _stub_cleanup_calls(monkeypatch)
    group = create_document_group("shared", None, None, created_by="user-1")
    old = create_document("paper_v1.pdf", "paper.pdf", "user-1", document_group_id=group.id)
    update_status("paper_v1.pdf", STATUS_DONE)
    create_document("paper_v1_copy.pdf", "paper.pdf", "user-1", document_group_id=group.id)

    _stub_find_duplicate(monkeypatch, DuplicateInfo(matched_filename="paper_v1.pdf", similarity=1.0, exact=True))

    result = worker._handle_duplicate("paper_v1_copy.pdf", "identical text")

    assert result == worker.EXACT_DUPLICATE_SKIPPED
    assert get_document(old.id).status == STATUS_DONE  # untouched, not superseded
    assert calls["qdrant"] == []


def test_no_duplicate_found_is_a_complete_noop(monkeypatch):
    reset_app_db()
    calls = _stub_cleanup_calls(monkeypatch)
    _stub_find_duplicate(monkeypatch, None)

    assert worker._handle_duplicate("paper.pdf", "unique text") is None
    assert calls["qdrant"] == []
    assert calls["tables"] == []


def test_delete_paper_removes_every_derived_store(monkeypatch):
    """A deleted PDF leaves nothing behind - including its dedup signature,
    which would otherwise make a later re-upload of the same paper be
    skipped as an "exact duplicate" of something no longer indexed."""
    reset_app_db()
    calls = _stub_cleanup_calls(monkeypatch)

    worker.delete_paper("paper.pdf", object())

    assert calls == {
        "qdrant": ["paper.pdf"],
        "tables": ["paper.pdf"],
        "graph": ["paper.pdf"],
        "signature": ["paper.pdf"],
    }
