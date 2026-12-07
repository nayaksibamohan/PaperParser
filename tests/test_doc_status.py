import threading

from tests.conftest import reset_app_db

from app.doc_status import (
    STATUS_DELETED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PARSING,
    STATUS_SUPERSEDED,
    STATUS_UPLOADED,
    create_document,
    delete_document_and_events,
    get_document,
    get_document_by_object_key,
    list_documents,
    list_events_since,
    mark_superseded,
    update_status,
    update_status_if_exists,
)


def _use_tmp_db():
    reset_app_db()


def test_create_document_sets_uploaded_status_and_logs_an_event():
    _use_tmp_db()
    document = create_document("abc_paper.pdf", "paper.pdf", "user-1")

    assert document.status == STATUS_UPLOADED
    assert document.owner_user_id == "user-1"

    events = list_events_since(document.id)
    assert [e.stage for e in events] == [STATUS_UPLOADED]


def test_update_status_appends_event_and_updates_current_status():
    _use_tmp_db()
    document = create_document("abc_paper.pdf", "paper.pdf", "user-1")

    update_status("abc_paper.pdf", "parsing")
    update_status("abc_paper.pdf", STATUS_DONE)

    refreshed = get_document(document.id)
    assert refreshed.status == STATUS_DONE

    events = list_events_since(document.id)
    assert [e.stage for e in events] == [STATUS_UPLOADED, "parsing", STATUS_DONE]


def test_update_status_stores_detail_message():
    _use_tmp_db()
    document = create_document("abc_paper.pdf", "paper.pdf", "user-1")

    update_status("abc_paper.pdf", STATUS_FAILED, detail="boom")

    refreshed = get_document(document.id)
    assert refreshed.status == STATUS_FAILED
    assert refreshed.status_detail == "boom"


def test_update_status_creates_owner_less_document_when_none_exists():
    """Covers the direct-S3-upload fallback: worker.py calls update_status
    for object keys that were never created via POST /documents (e.g. a
    file dropped straight into the bucket)."""
    _use_tmp_db()

    update_status("never_uploaded_through_api.pdf", "parsing")

    documents = list_documents(owner_user_id=None)
    assert len(documents) == 1
    assert documents[0].object_key == "never_uploaded_through_api.pdf"
    assert documents[0].owner_user_id is None


def test_list_events_since_only_returns_events_after_given_id():
    _use_tmp_db()
    document = create_document("abc_paper.pdf", "paper.pdf", "user-1")
    update_status("abc_paper.pdf", "parsing")
    update_status("abc_paper.pdf", "chunking")

    all_events = list_events_since(document.id)
    assert len(all_events) == 3

    later_events = list_events_since(document.id, after_id=all_events[0].id)
    assert [e.stage for e in later_events] == ["parsing", "chunking"]


def test_mark_superseded_sets_status_and_pointer():
    _use_tmp_db()
    old = create_document("old_v1.pdf", "paper.pdf", "user-1")
    update_status("old_v1.pdf", STATUS_DONE)
    new = create_document("new_v2.pdf", "paper.pdf", "user-1")

    result = mark_superseded("old_v1.pdf", superseded_by_document_id=new.id)

    assert result is not None
    assert result.status == STATUS_SUPERSEDED
    assert result.superseded_by_document_id == new.id
    refreshed = get_document(old.id)
    assert refreshed.status == STATUS_SUPERSEDED
    assert refreshed.superseded_by_document_id == new.id
    assert [e.stage for e in list_events_since(old.id)][-1] == STATUS_SUPERSEDED


def test_mark_superseded_is_a_noop_for_unknown_object_key():
    _use_tmp_db()
    assert mark_superseded("does-not-exist.pdf", superseded_by_document_id="whatever") is None


def test_mark_superseded_does_not_resupersede_a_terminal_document():
    _use_tmp_db()
    old = create_document("old_v1.pdf", "paper.pdf", "user-1")
    update_status("old_v1.pdf", STATUS_DELETED)

    assert mark_superseded("old_v1.pdf", superseded_by_document_id="some-new-id") is None
    assert get_document(old.id).status == STATUS_DELETED


def test_list_documents_scopes_to_owner():
    _use_tmp_db()
    create_document("a.pdf", "a.pdf", "user-1")
    create_document("b.pdf", "b.pdf", "user-2")

    user_1_docs = list_documents(owner_user_id="user-1")
    assert [d.object_key for d in user_1_docs] == ["a.pdf"]


# --- Regression tests for the review-found bugs fixed in this same change --


def test_create_document_and_update_status_race_on_a_brand_new_object_key_does_not_raise():
    """POST /documents writes to S3 before create_document commits its row,
    so a fast-reacting worker can call update_status for that same
    never-before-seen object_key in the gap - both would otherwise race to
    INSERT the same unique object_key and one side would raise an unhandled
    IntegrityError. A threading.Barrier forces genuine simultaneity rather
    than hoping for unlucky timing."""
    _use_tmp_db()
    object_key = "brand_new_never_seen.pdf"
    barrier = threading.Barrier(2)
    errors = []

    def do_create():
        barrier.wait()
        try:
            create_document(object_key, "original.pdf", "user-a")
        except Exception as exc:  # noqa: BLE001 - capturing for the assertion below
            errors.append(exc)

    def do_update():
        barrier.wait()
        try:
            update_status(object_key, STATUS_PARSING)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=do_create), threading.Thread(target=do_update)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f"race produced unhandled error(s): {errors}"

    documents = list_documents(owner_user_id="user-a")
    assert len(documents) == 1
    assert documents[0].object_key == object_key
    assert documents[0].original_filename == "original.pdf"


def test_update_status_does_not_regress_a_stale_pipeline_stage():
    """A stale/duplicate SQS delivery can replay an earlier pipeline stage
    after a later one already committed (worker.py is designed to tolerate
    at-least-once delivery and is scaled horizontally) - Document.status
    must not regress backward when that happens, even though the event is
    still recorded for the audit trail."""
    _use_tmp_db()
    document = create_document("paper.pdf", "paper.pdf", "user-a")

    update_status("paper.pdf", STATUS_DONE)
    update_status("paper.pdf", STATUS_PARSING)

    refreshed = get_document(document.id)
    assert refreshed.status == STATUS_DONE

    events = list_events_since(document.id)
    assert [e.stage for e in events] == [STATUS_UPLOADED, STATUS_DONE, STATUS_PARSING]


def test_update_status_allows_forward_progress_after_a_failed_retry():
    """The regression guard must not block the legitimate case: a failed
    attempt being retried from the top of the pipeline."""
    _use_tmp_db()
    document = create_document("paper.pdf", "paper.pdf", "user-a")

    update_status("paper.pdf", STATUS_FAILED)
    update_status("paper.pdf", STATUS_PARSING)

    refreshed = get_document(document.id)
    assert refreshed.status == STATUS_PARSING


def test_create_document_defaults_document_group_id_when_omitted():
    """POST /documents always supplies an explicit document_group_id now,
    but callers that don't (existing tests, and worker.py's own get-or-
    create fallback) still need document_group_id populated - it's a
    NOT NULL column (ACCESS_CONTROL_DESIGN.md sec.4/9)."""
    _use_tmp_db()
    document = create_document("paper.pdf", "paper.pdf", "user-a")

    from app.document_groups import get_or_create_default_document_group

    assert document.document_group_id == get_or_create_default_document_group().id


def test_create_document_honors_an_explicit_document_group_id():
    _use_tmp_db()
    from app.document_groups import create_document_group

    group = create_document_group("Docs", None, None, created_by="admin-1")
    document = create_document("paper.pdf", "paper.pdf", "user-a", document_group_id=group.id)

    assert document.document_group_id == group.id


# --- ACCESS_CONTROL_DESIGN.md sec.4: deletion must not resurrect a document -


def test_update_status_if_exists_is_a_no_op_for_an_unknown_object_key():
    """The DELETE /documents/{id} + worker.py's s3:ObjectRemoved fix: once a
    Document row is hard-deleted, the matching S3 delete's own notification
    must not recreate an owner-less zombie row for it."""
    _use_tmp_db()

    update_status_if_exists("never-existed.pdf", STATUS_DELETED)

    assert list_documents(owner_user_id=None) == []


def test_update_status_if_exists_updates_a_real_row_normally():
    """A genuine direct-S3-drop deletion (a row that DOES exist) still gets
    its status recorded normally."""
    _use_tmp_db()
    document = create_document("paper.pdf", "paper.pdf", "user-a")

    update_status_if_exists("paper.pdf", STATUS_DELETED)

    refreshed = get_document(document.id)
    assert refreshed.status == STATUS_DELETED
    events = list_events_since(document.id)
    assert [e.stage for e in events] == [STATUS_UPLOADED, STATUS_DELETED]


def test_update_status_bumps_content_version_when_a_document_reaches_done():
    """"ACCESS_CONTROL_DESIGN.md sec.5: content_version bumps whenever a
    document finishes processing into the group (or is deleted from it),
    so a cache entry computed before this document existed becomes
    unreachable the instant it's queryable."""
    _use_tmp_db()
    from app.document_groups import create_document_group, get_document_group

    group = create_document_group("Docs", None, None, created_by="admin-1")
    create_document("paper.pdf", "paper.pdf", "user-a", document_group_id=group.id)
    before = get_document_group(group.id).content_version

    update_status("paper.pdf", STATUS_PARSING)
    assert get_document_group(group.id).content_version == before  # not yet done

    update_status("paper.pdf", STATUS_DONE)
    assert get_document_group(group.id).content_version == before + 1

    # A later, unrelated status change (e.g. a stale event) must not bump
    # it again.
    update_status("paper.pdf", STATUS_PARSING)
    assert get_document_group(group.id).content_version == before + 1


def test_update_status_if_exists_bumps_content_version_on_delete():
    _use_tmp_db()
    from app.document_groups import create_document_group, get_document_group

    group = create_document_group("Docs", None, None, created_by="admin-1")
    create_document("paper.pdf", "paper.pdf", "user-a", document_group_id=group.id)
    before = get_document_group(group.id).content_version

    update_status_if_exists("paper.pdf", STATUS_DELETED)

    assert get_document_group(group.id).content_version == before + 1


def test_delete_document_and_events_removes_both_rows():
    _use_tmp_db()
    document = create_document("paper.pdf", "paper.pdf", "user-a")
    update_status("paper.pdf", STATUS_DONE)

    delete_document_and_events(document.id)

    assert get_document(document.id) is None
    assert list_events_since(document.id) == []
    assert get_document_by_object_key("paper.pdf") is None
