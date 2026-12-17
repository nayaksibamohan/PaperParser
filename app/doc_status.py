"""Document processing status + append-only event log - backs the live
processing-stage view (GET /documents/{id}/events/stream) and the
/documents list/detail endpoints in api.py.

update_status is called from both api.py (POST /documents, at upload time)
and worker.py (at each pipeline stage): object_key is the natural join key
between them, since it's the exact same S3 key both sides already thread
through every existing function (worker.py's `filename` parameter IS the
object_key).
"""

from sqlalchemy.exc import IntegrityError

from app.db import get_session
from app.models import Document, DocumentEvent

STATUS_UPLOADED = "uploaded"
STATUS_PARSING = "parsing"
STATUS_CHUNKING = "chunking"
STATUS_EMBEDDING = "embedding"
STATUS_INDEXING = "indexing"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_DUPLICATE = "duplicate"
STATUS_DELETED = "deleted"

# A newer upload in the same Document Group was detected (app.dedup) as a
# near-duplicate of this document - e.g. a revised arXiv preprint - and this
# older version was retired in its favor. Distinct from STATUS_DUPLICATE
# (which marks the NEW upload when it's an exact byte-for-byte repeat of an
# existing one, and is never indexed at all): a superseded document WAS
# fully indexed at some point, and is only now being retired.
STATUS_SUPERSEDED = "superseded"

# The only two transitions that change what a Document Group's resolved
# object_key set (and therefore its retrieval-time content) looks like -
# DONE adds a newly-queryable document, DELETED removes one.
# ACCESS_CONTROL_DESIGN.md sec.5 requires content_version to bump on
# exactly these, so every cache entry computed against the group's old
# contents becomes unreachable.
_CONTENT_VERSION_BUMPING_STATUSES = {STATUS_DONE, STATUS_DELETED, STATUS_SUPERSEDED}

# Every status a Document row can ever be in. Kept distinct from
# STREAM_TERMINAL_STATUSES below: STATUS_FAILED belongs here (nothing
# further is expected of THIS attempt) but not there (worker.py's own
# retry-via-SQS-redelivery design means a "failed" attempt is often
# followed by a fresh, successful one for the same object_key).
TERMINAL_STATUSES = {STATUS_DONE, STATUS_FAILED, STATUS_DUPLICATE, STATUS_DELETED, STATUS_SUPERSEDED}

# The statuses that should actually end a live GET /documents/{id}/events/
# stream connection - i.e. no further DocumentEvent is expected for this
# object_key, ever. STATUS_FAILED is deliberately excluded: a failed
# attempt may still be retried and eventually reach STATUS_DONE (see
# worker.py's _handle_message, which leaves a failed message on the queue
# for SQS to redeliver rather than treating one failure as final).
STREAM_TERMINAL_STATUSES = {STATUS_DONE, STATUS_DUPLICATE, STATUS_DELETED, STATUS_SUPERSEDED}

# The forward-progress pipeline a single ingestion attempt moves through.
# Used by update_status to reject a stale/duplicate delivery replaying an
# earlier stage after a later one already committed (see update_status) -
# deliberately does NOT include STATUS_FAILED/STATUS_DUPLICATE/
# STATUS_DELETED, since those are terminal *outcomes* of an attempt, not
# pipeline stages, and a fresh retry legitimately re-enters at
# STATUS_PARSING after a STATUS_FAILED outcome.
_PIPELINE_ORDER = (STATUS_UPLOADED, STATUS_PARSING, STATUS_CHUNKING, STATUS_EMBEDDING, STATUS_INDEXING, STATUS_DONE)
_PIPELINE_RANK = {status: rank for rank, status in enumerate(_PIPELINE_ORDER)}


def _is_stale_pipeline_regression(current_status: str, new_status: str) -> bool:
    if current_status not in _PIPELINE_RANK or new_status not in _PIPELINE_RANK:
        return False
    return _PIPELINE_RANK[new_status] < _PIPELINE_RANK[current_status]


def _get_or_create_by_object_key(session, object_key: str) -> Document:
    """Falls back to creating an owner-less Document row when update_status
    is called for an object_key that was never created via create_document
    - e.g. a PDF dropped directly into the S3 bucket rather than uploaded
    through POST /documents. Status tracking should degrade gracefully for
    that case, not require every file to have come through the new upload
    endpoint. The fallback row lands in the well-known default Document
    Group (ACCESS_CONTROL_DESIGN.md sec.4), same as the one-time migration
    cutover does for pre-existing rows - document_group_id has no null/
    ungrouped state to special-case.

    Races against create_document's own INSERT for a brand-new object_key
    (POST /documents writes to S3 before the Document row commits, so a
    fast-reacting worker can call update_status for that same key in the
    gap) - the retry-after-IntegrityError below is what makes that race
    safe instead of raising an unhandled UNIQUE-constraint error.
    """
    document = session.query(Document).filter(Document.object_key == object_key).one_or_none()
    if document is not None:
        return document
    from app.document_groups import get_or_create_default_document_group

    default_group_id = get_or_create_default_document_group().id
    document = Document(
        object_key=object_key, original_filename=object_key, owner_user_id=None, document_group_id=default_group_id
    )
    session.add(document)
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        document = session.query(Document).filter(Document.object_key == object_key).one()
    return document


def create_document(
    object_key: str,
    original_filename: str,
    owner_user_id: str | None,
    document_group_id: str | None = None,
    size_bytes: int | None = None,
) -> Document:
    if document_group_id is None:
        from app.document_groups import get_or_create_default_document_group

        document_group_id = get_or_create_default_document_group().id
    with get_session() as session:
        document = Document(
            object_key=object_key,
            original_filename=original_filename,
            owner_user_id=owner_user_id,
            document_group_id=document_group_id,
            size_bytes=size_bytes,
            status=STATUS_UPLOADED,
        )
        session.add(document)
        try:
            session.flush()
        except IntegrityError:
            # _get_or_create_by_object_key's fallback path already won this
            # exact race (a worker reacted to the S3 upload before this
            # INSERT committed) and created an owner-less row - claim it
            # rather than erroring out of the upload request or leaving an
            # orphaned row nobody can ever see via GET /documents.
            session.rollback()
            document = session.query(Document).filter(Document.object_key == object_key).one()
            document.original_filename = original_filename
            document.owner_user_id = owner_user_id
            document.document_group_id = document_group_id
            document.size_bytes = size_bytes
            # Must clarify explicitly: this function expunges `document`
            # below before returning, and with autoflush disabled (see
            # app.db.get_session), expunging an object drops any of its
            # still-unflushed pending changes instead of letting the outer
            # get_session()'s final commit() pick them up.
            session.flush()
        session.add(DocumentEvent(document_id=document.id, stage=STATUS_UPLOADED))
        session.expunge(document)
        return document


def _bump_content_version_if_applicable(document_group_id: str | None) -> None:
    if document_group_id is None:
        return
    from app.document_groups import bump_content_version

    bump_content_version(document_group_id)


def update_status(object_key: str, status: str, detail: str | None = None) -> None:
    bump_group_id = None
    with get_session() as session:
        document = _get_or_create_by_object_key(session, object_key)
        # A stale/duplicate SQS delivery can replay an earlier pipeline
        # stage after a later one already committed (worker.py is designed
        # to tolerate at-least-once delivery and is scaled horizontally) -
        # record the event either way, for the audit trail, but don't let
        # Document.status regress on top of already-newer progress.
        if not _is_stale_pipeline_regression(document.status, status):
            document.status = status
            document.status_detail = detail
            if status in _CONTENT_VERSION_BUMPING_STATUSES:
                bump_group_id = document.document_group_id
        session.add(DocumentEvent(document_id=document.id, stage=status, message=detail))
    _bump_content_version_if_applicable(bump_group_id)


def update_status_if_exists(object_key: str, status: str, detail: str | None = None) -> None:
    """Like update_status, but a no-op (does not create a row) if no
    Document exists for object_key - used for events that must never
    resurrect a hard-deleted document as an owner-less zombie row
    (DELETE /documents/{id} removes the S3 object itself, which triggers
    the same S3:ObjectRemoved notification worker.py's _delete_paper
    handles for a genuine direct-S3-drop deletion; that handler must treat
    a missing row as "already deleted" rather than recreating one - see
    ACCESS_CONTROL_DESIGN.md sec.4).
    """
    bump_group_id = None
    with get_session() as session:
        document = session.query(Document).filter(Document.object_key == object_key).one_or_none()
        if document is None:
            return
        if not _is_stale_pipeline_regression(document.status, status):
            document.status = status
            document.status_detail = detail
            if status in _CONTENT_VERSION_BUMPING_STATUSES:
                bump_group_id = document.document_group_id
        session.add(DocumentEvent(document_id=document.id, stage=status, message=detail))
    _bump_content_version_if_applicable(bump_group_id)


def delete_document_and_events(document_id: str, purge_actions=None, reason: str = "deleted") -> None:
    """Removes a Document row and its DocumentEvent rows outright - there's
    no is_deactivated for a document, since the underlying S3 object is
    actually gone, not deactivated (ACCESS_CONTROL_DESIGN.md sec.4/9).
    DocumentEvent rows are deleted explicitly first: there's no
    ON DELETE CASCADE (this database doesn't enforce foreign keys at all -
    see app/db.py), so an unlinked delete would leave them as silent
    orphans.

    `purge_actions` (app.outbox.ALL_ACTIONS for a user delete) records the
    cleanup this delete owes - vectors, the S3 object, tables, graph edges,
    the dedup signature - in the SAME transaction, so the delete can never
    commit without the promise to clean up after it (see app.outbox).
    """
    with get_session() as session:
        document = session.query(Document).filter(Document.id == document_id).one_or_none()
        session.query(DocumentEvent).filter(DocumentEvent.document_id == document_id).delete()
        session.query(Document).filter(Document.id == document_id).delete()
        if purge_actions and document is not None:
            from app import outbox

            outbox.enqueue(session, document.object_key, purge_actions, reason=reason)


def get_document_by_object_key(object_key: str) -> Document | None:
    with get_session() as session:
        document = session.query(Document).filter(Document.object_key == object_key).one_or_none()
        if document is not None:
            session.expunge(document)
        return document


_ALREADY_RETIRED_STATUSES = {STATUS_DELETED, STATUS_SUPERSEDED}


def mark_superseded(object_key: str, superseded_by_document_id: str, purge_actions=None) -> Document | None:
    """Retires an older version of a paper in favor of a newer upload
    detected as its near-duplicate (see worker.py's _handle_duplicate) -
    sets status=STATUS_SUPERSEDED and records which document replaced it.
    A no-op (returns None) if object_key has no Document row at all, or is
    already deleted or superseded - the expected, normal precondition is
    STATUS_DONE (a fully-indexed document becoming outdated), not something
    to guard against.

    `purge_actions` (app.outbox.DERIVED_ACTIONS from the worker) records the
    cleanup the retired version owes in the SAME transaction as the status
    change: otherwise a crash right after "superseded" was committed would
    leave its chunks searchable forever.
    """
    bump_group_id = None
    with get_session() as session:
        document = session.query(Document).filter(Document.object_key == object_key).one_or_none()
        if document is None or document.status in _ALREADY_RETIRED_STATUSES:
            return None
        document.status = STATUS_SUPERSEDED
        document.status_detail = f"Superseded by document {superseded_by_document_id}"
        document.superseded_by_document_id = superseded_by_document_id
        bump_group_id = document.document_group_id
        session.add(DocumentEvent(document_id=document.id, stage=STATUS_SUPERSEDED, message=document.status_detail))
        if purge_actions:
            from app import outbox

            outbox.enqueue(session, object_key, purge_actions, reason="superseded")
        session.flush()
        session.expunge(document)
    _bump_content_version_if_applicable(bump_group_id)
    return document


def get_document(document_id: str) -> Document | None:
    with get_session() as session:
        document = session.query(Document).filter(Document.id == document_id).one_or_none()
        if document is not None:
            session.expunge(document)
        return document


def list_documents(owner_user_id: str | None) -> list[Document]:
    with get_session() as session:
        documents = (
            session.query(Document)
            .filter(Document.owner_user_id == owner_user_id)
            .order_by(Document.created_at.desc())
            .all()
        )
        for document in documents:
            session.expunge(document)
        return documents


def list_all_documents() -> list[Document]:
    """Unfiltered, for the admin view - list_documents always scopes to
    one owner, which is what every non-admin caller needs."""
    with get_session() as session:
        documents = session.query(Document).order_by(Document.created_at.desc()).all()
        for document in documents:
            session.expunge(document)
        return documents


def list_events_since(document_id: str, after_id: int = 0) -> list[DocumentEvent]:
    with get_session() as session:
        events = (
            session.query(DocumentEvent)
            .filter(DocumentEvent.document_id == document_id, DocumentEvent.id > after_id)
            .order_by(DocumentEvent.id.asc())
            .all()
        )
        for event in events:
            session.expunge(event)
        return events
