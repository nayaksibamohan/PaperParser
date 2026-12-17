"""ASGI middleware that refuses an oversized POST /documents body BEFORE the
framework parses it.

Why it has to be middleware: FastAPI resolves `file: UploadFile = File(...)`
(i.e. parses the whole multipart body, spooling it to a temp file) before the
endpoint function runs. A size check inside the endpoint therefore only fires
after a 5 GB upload has already been received and written to disk. Here the
declared Content-Length is checked up front, and the bytes actually received
are counted as they stream in (for chunked uploads that declare nothing), so
the connection is cut as soon as the limit is passed.

(nginx's client_max_body_size in gateway/ and web/ is a coarser, independent
first line of defence; this one also protects requests that bypass nginx.)
"""

from typing import Callable

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.logging_config import get_logger
from app.upload_validation import UPLOADS_REJECTED

logger = get_logger(__name__)

# The multipart envelope (boundaries, the document_group_id field, headers)
# adds a little to the file's own size.
MULTIPART_OVERHEAD_BYTES = 1024 * 1024


class _BodyTooLarge(Exception):
    pass


class MaxBodySizeMiddleware:
    def __init__(self, app: ASGIApp, *, path: str, method: str, max_body_bytes: Callable[[], int]):
        self.app = app
        self.path = path
        self.method = method
        # A callable so the limit follows settings (and test overrides) rather
        # than being frozen when the app object is built.
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != self.method or scope["path"] != self.path:
            await self.app(scope, receive, send)
            return

        limit = self.max_body_bytes() + MULTIPART_OVERHEAD_BYTES
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None:
            try:
                declared_size = int(declared)
            except ValueError:
                declared_size = 0
            if declared_size > limit:
                await self._too_large(scope, receive, send, limit)
                return

        received = 0
        response_started = False

        async def counting_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLarge
            return message

        async def tracking_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _BodyTooLarge:
            if response_started:
                raise
            await self._too_large(scope, receive, send, limit)

    async def _too_large(self, scope: Scope, receive: Receive, send: Send, limit: int) -> None:
        UPLOADS_REJECTED.labels(reason="too_large").inc()
        logger.warning("upload_body_too_large", extra={"limit_bytes": limit})
        response = JSONResponse(
            {"detail": f"Upload is larger than the {(limit - MULTIPART_OVERHEAD_BYTES) // (1024 * 1024)} MB limit."},
            status_code=413,
            headers={"Connection": "close"},
        )
        await response(scope, receive, send)
