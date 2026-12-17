import asyncio
import json
import re
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from starlette.responses import Response, StreamingResponse

from app import cost_budget, telemetry
from app.auth import Principal, get_current_principal
from app.aws_clients import build_s3_client
from app.config import settings
from app.doc_status import (
    STATUS_UPLOADED,
    STREAM_TERMINAL_STATUSES,
    TERMINAL_STATUSES,
    create_document,
    delete_document_and_events,
    get_document,
    list_all_documents,
    list_events_since,
)
from app.document_groups import (
    bump_content_version,
    get_document_group,
    is_group_reachable_by_user,
    list_documents_for_user,
    user_can_upload,
)
from app.logging_config import get_logger
from app import outbox
from app.index_writer import set_document_group_everywhere
from app.qdrant_store import get_qdrant_client
from app.malware_scan import scan_upload_or_reject
from app.schemas import DocumentEventResponse, DocumentResponse
from app.upload_validation import (
    check_upload_quota,
    read_upload_limited,
    sanitize_display_filename,
    validate_pdf,
)

logger = get_logger(__name__)
router = APIRouter()

# How often GET /documents/{id}/events/stream polls for new
# DocumentEvent rows, and the longest it holds a connection open before
# giving up - large PDFs (vision descriptions, contextual blurbs over many
# chunks) can legitimately take several minutes, but a stuck/abandoned
# client shouldn't hold a thread open forever.
DOCUMENT_STREAM_POLL_INTERVAL_S = 1.0
DOCUMENT_STREAM_MAX_SECONDS = 1800

# Matches Path(...).name (so a client-supplied path like "../../etc/passwd"
# contributes only "passwd") with anything outside this set flattened to
# "_" before being prefixed with a fresh uuid4 - the prefix alone already
# guarantees uniqueness; the character filter exists only to keep the S3
# key free of anything that would need URL-escaping or could be misread as
# a directory separator.
_UNSAFE_OBJECT_KEY_CHARS = re.compile(r"[^A-Za-z0-9._-]")
# Keeps S3 keys (and the 1024-char object_key column) comfortably short however
# long the client-supplied name is; the original name lives in original_filename.
_MAX_OBJECT_KEY_BASENAME_CHARS = 100


def _safe_object_key(filename: str) -> str:
    base = _UNSAFE_OBJECT_KEY_CHARS.sub("_", Path(filename).name) or "upload.pdf"
    if len(base) > _MAX_OBJECT_KEY_BASENAME_CHARS:
        stem, dot, ext = base.rpartition(".")
        base = f"{stem[: _MAX_OBJECT_KEY_BASENAME_CHARS - len(ext) - 1]}.{ext}" if dot and len(ext) <= 10 else base[:_MAX_OBJECT_KEY_BASENAME_CHARS]
    return f"{uuid.uuid4()}_{base}"


def _can_delete_document(document, principal: Principal) -> bool:
    is_owner_or_admin = principal.role == "admin" or (
        document.owner_user_id is not None and document.owner_user_id == principal.id
    )
    return is_owner_or_admin and document.status in TERMINAL_STATUSES


def _document_response(document, principal: Principal) -> DocumentResponse:
    return DocumentResponse(
        id=document.id,
        object_key=document.object_key,
        original_filename=document.original_filename,
        owner_user_id=document.owner_user_id,
        document_group_id=document.document_group_id,
        status=document.status,
        status_detail=document.status_detail,
        superseded_by_document_id=document.superseded_by_document_id,
        created_at=document.created_at,
        updated_at=document.updated_at,
        can_delete=_can_delete_document(document, principal),
    )


def _can_reach_document(document, principal: Principal) -> bool:
    return principal.role == "admin" or is_group_reachable_by_user(principal.id, document.document_group_id)


def _relabel_chunks_best_effort(object_key: str, document_group_id: str) -> None:
    """Never fails the upload: the worker re-checks the group itself when it
    finishes indexing, and `reindex verify` audits labels."""
    try:
        set_document_group_everywhere(get_qdrant_client(), settings.qdrant_collection, object_key, document_group_id)
    except Exception:
        logger.exception("document_group_relabel_failed", extra={"object_key": object_key})


@router.post("/documents", response_model=DocumentResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    document_group_id: str = Form(...),
    principal: Principal = Depends(get_current_principal),
):
    # What the UI/logs show: no path parts, control or bidi-override characters.
    filename = sanitize_display_filename(file.filename)
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    if get_document_group(document_group_id) is None:
        raise HTTPException(status_code=404, detail="Document group not found")
    if not user_can_upload(principal, document_group_id):
        raise HTTPException(status_code=403, detail="No active User Group grants upload access to this Document Group")

    # Cheapest refusals first, before the body is read: an account that is out
    # of budget or of uploads for today costs us nothing but these queries.
    # (Ingestion is the most expensive thing a user can trigger: every page is
    # OCR'd, embedded and run through several LLM calls.)
    await run_in_threadpool(cost_budget.enforce_budget, principal)
    await run_in_threadpool(check_upload_quota, principal, None)

    # Bounded read, then magic bytes + pypdf structure/page-count checks (CPU
    # work, so off the event loop), then the storage quota with the real size,
    # then the optional virus scan. Nothing reaches S3 unless all of it passes.
    content = await read_upload_limited(file, settings.max_upload_bytes)
    await run_in_threadpool(validate_pdf, content)
    await run_in_threadpool(check_upload_quota, principal, len(content))
    await run_in_threadpool(scan_upload_or_reject, content)

    object_key = _safe_object_key(filename)
    telemetry.set_attributes(**{"document.object_key": object_key, "document.size_bytes": len(content)})
    build_s3_client().put_object(
        Bucket=settings.s3_bucket_name,
        Key=object_key,
        Body=content,
        ContentType="application/pdf",
        # Encryption at rest (SSE-S3) - the source PDFs themselves were
        # previously stored unencrypted. LocalStack (dev) accepts this
        # parameter as a no-op; real AWS S3 encrypts the object server-side.
        ServerSideEncryption="AES256",
        # The S3 -> SQS notification carries no trace context, so the upload's
        # trace id rides along as object metadata; the worker reads it back
        # (worker._upload_trace_carrier) and continues the same trace.
        Metadata=telemetry.inject_traceparent(),
    )

    # Every principal - including the service (X-API-KEY) and anonymous
    # identities - consistently owns what it uploads, so it can list/fetch
    # it back later via the exact same principal.id. owner_user_id being a
    # nullable FK is only for documents that arrive via direct S3 upload
    # outside this endpoint (worker.py's _get_or_create_by_object_key
    # fallback), never for a real caller of POST /documents. Access is
    # governed by document_group_id, not owner_user_id, from here on
    # (ACCESS_CONTROL_DESIGN.md sec.4).
    document = create_document(
        object_key, filename, principal.id, document_group_id=document_group_id, size_bytes=len(content)
    )
    if document.status != STATUS_UPLOADED:
        # create_document claimed a row the worker had already created (the
        # S3 event beat this INSERT): the worker may have stamped the chunks
        # with the default group before this upload's real group was known.
        _relabel_chunks_best_effort(document.object_key, document.document_group_id)
    logger.info(
        "document_uploaded",
        extra={"object_key": object_key, "owner_user_id": principal.id, "document_group_id": document_group_id},
    )
    return _document_response(document, principal)


@router.get("/documents", response_model=list[DocumentResponse])
def list_documents_endpoint(
    document_group_id: str | None = None, principal: Principal = Depends(get_current_principal)
):
    if principal.role == "admin":
        documents = list_all_documents() if document_group_id is None else [
            d for d in list_all_documents() if d.document_group_id == document_group_id
        ]
    else:
        documents = list_documents_for_user(principal.id, document_group_id)
    return [_document_response(d, principal) for d in documents]


@router.get("/documents/{document_id}", response_model=DocumentResponse)
def get_document_endpoint(document_id: str, principal: Principal = Depends(get_current_principal)):
    document = get_document(document_id)
    # Not found and not-reachable are deliberately indistinguishable (404,
    # not 403) so this endpoint can't be used to enumerate other groups'
    # document ids/filenames.
    if document is None or not _can_reach_document(document, principal):
        raise HTTPException(status_code=404, detail="Document not found")
    return _document_response(document, principal)


@router.delete("/documents/{document_id}", status_code=204)
def delete_document_endpoint(document_id: str, principal: Principal = Depends(get_current_principal)):
    document = get_document(document_id)
    if document is None or not _can_reach_document(document, principal):
        raise HTTPException(status_code=404, detail="Document not found")
    if not _can_delete_document(document, principal):
        if document.status not in TERMINAL_STATUSES:
            raise HTTPException(status_code=400, detail="Document is still processing")
        raise HTTPException(status_code=403, detail="Only the uploader or an admin may delete this document")

    # Decide in Postgres, clean up afterwards (app.outbox). One transaction
    # removes the Document AND records every cleanup step it owes (vectors, the
    # S3 object, tables, graph edges, dedup signature), so the delete can never
    # commit without the promise to clean up - and a crash or an outage of
    # Qdrant/S3 right now no longer leaves the stores disagreeing: the
    # background runner finishes whatever this request could not.
    delete_document_and_events(document_id, purge_actions=outbox.ALL_ACTIONS, reason="deleted")
    bump_content_version(document.document_group_id)
    # Try the steps right away so the common case is complete before we
    # answer. A failure is not the user's problem: the entries stay queued.
    try:
        result = outbox.process_pending(object_key=document.object_key)
        if result.retried or result.dead:
            logger.warning(
                "document_cleanup_deferred",
                extra={"document_id": document_id, "object_key": document.object_key, "retried": result.retried},
            )
    except Exception:
        logger.exception("document_cleanup_deferred", extra={"document_id": document_id, "object_key": document.object_key})
    logger.info("document_deleted", extra={"document_id": document_id, "object_key": document.object_key})
    return Response(status_code=204)


@router.get("/documents/{document_id}/events/stream")
async def stream_document_events(document_id: str, principal: Principal = Depends(get_current_principal)):
    document = get_document(document_id)
    if document is None or not _can_reach_document(document, principal):
        raise HTTPException(status_code=404, detail="Document not found")

    async def event_stream():
        # An ASYNC generator, not a plain one: Starlette hands a plain sync
        # generator to StreamingResponse via iterate_in_threadpool, which
        # would tie up a slot in the same shared anyio thread-pool limiter
        # every other sync-def route in this API is dispatched through -
        # for up to DOCUMENT_STREAM_MAX_SECONDS, per open stream. An async
        # generator is awaited directly on the event loop instead, so
        # asyncio.sleep below yields control without holding a thread-pool
        # slot at all. list_events_since's own DB read is still a
        # brief, synchronous, bounded call made directly on the event loop
        # thread - not fully async, but short enough not to matter, and far
        # better than blocking a pool thread for the whole stream.
        after_id = 0
        deadline = time.monotonic() + DOCUMENT_STREAM_MAX_SECONDS
        while True:
            for event in list_events_since(document_id, after_id):
                after_id = event.id
                payload = DocumentEventResponse.model_validate(event, from_attributes=True).model_dump(mode="json")
                yield f"data: {json.dumps(payload)}\n\n"
                if event.stage in STREAM_TERMINAL_STATUSES:
                    yield f"data: {json.dumps({'done': True})}\n\n"
                    return
            if time.monotonic() > deadline:
                yield f"data: {json.dumps({'done': True, 'timed_out': True})}\n\n"
                return
            await asyncio.sleep(DOCUMENT_STREAM_POLL_INTERVAL_S)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
