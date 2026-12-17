"""Everything an uploaded file must pass before it is stored in S3 and queued
for the (expensive, GPU/LLM-heavy) ingestion pipeline.

The checks run cheapest-first and each failure is counted in
`paperparser_uploads_rejected_total{reason=...}` so abuse shows up on a
dashboard rather than only in logs:

1. size        - read in 1 MiB chunks and stop at MAX_UPLOAD_BYTES (the ASGI
                 middleware in app.upload_limits already refuses an oversized
                 body before it is even parsed; this is the second line).
2. magic bytes - the content must start with %PDF-; the filename and the
                 client-sent Content-Type prove nothing.
3. structure   - pypdf must be able to open it, it must not need a password we
                 don't have, and it must have 1..MAX_PDF_PAGES pages. This is
                 what stops a crafted or corrupt file from crashing a worker
                 mid-job and being redelivered five times.
4. quota       - per-user uploads per day and total stored bytes.

What this does NOT do: sandbox the parser. pypdf only reads the page tree
(the page count comes from the file's own /Count), so a PDF that lies about its
page count can still reach the worker; the byte cap bounds how much work that
can be, and the worker's retry/dead-letter handling contains the rest.
"""

import io
import re
import unicodedata
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, UploadFile
from prometheus_client import Counter
from pypdf import PdfReader
from sqlalchemy import func

from app.auth import Principal
from app.config import settings
from app.db import get_session
from app.logging_config import get_logger
from app.models import Document

logger = get_logger(__name__)

UPLOADS_REJECTED = Counter(
    "paperparser_uploads_rejected_total", "Uploads refused before reaching storage, by reason", ["reason"]
)

PDF_MAGIC = b"%PDF-"
_READ_CHUNK_BYTES = 1024 * 1024
MAX_DISPLAY_FILENAME_CHARS = 200
_WHITESPACE_RE = re.compile(r"\s+")


def reject(status_code: int, reason: str, message: str, headers: dict | None = None) -> HTTPException:
    """Counts the rejection and builds the HTTPException to raise."""
    UPLOADS_REJECTED.labels(reason=reason).inc()
    logger.warning("upload_rejected", extra={"reason": reason})
    return HTTPException(status_code=status_code, detail=message, headers=headers)


async def read_upload_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Reads the whole upload but gives up as soon as it passes max_bytes,
    instead of buffering however much the client cares to send."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise reject(
                413, "too_large", f"File is larger than the {max_bytes // (1024 * 1024)} MB upload limit."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def validate_pdf(content: bytes, max_pages: int | None = None) -> int:
    """Raises HTTPException unless `content` is a readable, unencrypted PDF with
    a sane page count. Returns the page count. Blocking and CPU-bound - call it
    from a worker thread (starlette.concurrency.run_in_threadpool)."""
    max_pages = settings.max_pdf_pages if max_pages is None else max_pages
    if not content:
        raise reject(400, "empty", "The uploaded file is empty.")
    if not content.startswith(PDF_MAGIC):
        raise reject(400, "not_a_pdf", "File does not look like a valid PDF")

    try:
        reader = PdfReader(io.BytesIO(content), strict=False)
        if reader.is_encrypted:
            # PDFs that only restrict printing/copying open with an empty
            # password; one that needs a real password can't be parsed later.
            if not reader.decrypt(""):
                raise reject(400, "encrypted", "Password-protected PDFs are not supported.")
        page_count = len(reader.pages)
    except HTTPException:
        raise
    except Exception as exc:  # pypdf raises many types on malformed input, incl. RecursionError
        logger.info("upload_pdf_unreadable", extra={"error": repr(exc)})
        raise reject(400, "unreadable", "The file could not be read as a PDF (it may be corrupt).") from exc

    if page_count < 1:
        raise reject(400, "no_pages", "The PDF has no pages.")
    if page_count > max_pages:
        raise reject(422, "too_many_pages", f"The PDF has {page_count} pages; the limit is {max_pages}.")
    return page_count


def sanitize_display_filename(name: str | None) -> str:
    """The user-visible name stored on the Document row (and shown in the UI,
    logs and the admin view): directory parts dropped, control and
    direction-override characters (the "RLO" trick that makes `gpj.exe` display
    as `exe.jpg`) removed, whitespace collapsed, length capped with the .pdf
    suffix kept. Never empty."""
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    base = unicodedata.normalize("NFC", base)
    base = "".join(ch for ch in base if unicodedata.category(ch)[0] != "C")
    base = _WHITESPACE_RE.sub(" ", base).strip().strip(".")
    if not base:
        return "upload.pdf"
    if len(base) > MAX_DISPLAY_FILENAME_CHARS:
        stem, dot, ext = base.rpartition(".")
        ext = ext[:10] if dot else ""
        keep = MAX_DISPLAY_FILENAME_CHARS - (len(ext) + 1 if ext else 0)
        base = f"{(stem if dot else base)[:keep]}.{ext}" if ext else base[:MAX_DISPLAY_FILENAME_CHARS]
    return base


def _seconds_until_utc_midnight(now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((tomorrow - now).total_seconds()))


def check_upload_quota(principal: Principal, new_size_bytes: int | None) -> None:
    """Per-user limits on how much an account may push through ingestion.
    `new_size_bytes=None` checks only the upload COUNT (used before the body is
    read, so an over-quota user costs us nothing). Admins are exempt.

    Counted from the documents table, so deleting a document frees its bytes
    but does not give back today's upload count - deliberately, otherwise
    upload-then-delete in a loop would be unlimited. Two concurrent uploads can
    both pass the check and land slightly over the limit; that is accepted
    (the limits are abuse brakes, not billing)."""
    if principal.role == "admin":
        return
    now = datetime.now(timezone.utc)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    with get_session() as session:
        if settings.user_max_uploads_per_day > 0:
            uploads_today = (
                session.query(func.count(Document.id))
                .filter(Document.owner_user_id == principal.id, Document.created_at >= day_start)
                .scalar()
            )
            if uploads_today >= settings.user_max_uploads_per_day:
                raise reject(
                    429,
                    "daily_upload_quota",
                    f"Daily upload limit of {settings.user_max_uploads_per_day} documents reached; try again tomorrow.",
                    headers={"Retry-After": str(_seconds_until_utc_midnight(now))},
                )
        if settings.user_max_storage_bytes > 0 and new_size_bytes is not None:
            stored = (
                session.query(func.coalesce(func.sum(Document.size_bytes), 0))
                .filter(Document.owner_user_id == principal.id)
                .scalar()
            )
            if stored + new_size_bytes > settings.user_max_storage_bytes:
                limit_mb = settings.user_max_storage_bytes // (1024 * 1024)
                raise reject(
                    413,
                    "storage_quota",
                    f"Storage quota of {limit_mb} MB reached; delete some documents to upload more.",
                )
