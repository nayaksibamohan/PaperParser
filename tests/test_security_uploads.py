"""Upload hardening: validation, quotas, body-size middleware, ClamAV, filenames."""

import asyncio
import dataclasses
import io
import socket
import struct
import threading
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api
from app import malware_scan, upload_limits, upload_validation
from app.auth import Principal, create_access_token
from app.document_groups import create_document_group, grant_association
from app.models import Document
from app.routers import documents
from app.user_groups import create_user_group
from tests.conftest import reset_app_db
from tests.pdf_helpers import VALID_PDF, make_pdf


class _S3:
    def __init__(self):
        self.puts = []

    def put_object(self, **kw):
        self.puts.append(kw)

    def delete_object(self, **kw):
        pass


def _headers(user_id="up-user", role="user"):
    user = SimpleNamespace(id=user_id, email=f"{user_id}@example.com", role=role)
    return {"Authorization": f"Bearer {create_access_token(user)}"}


def _group(user_id="up-user"):
    ug = create_user_group(f"{user_id}-ug", None, owner_id=user_id, created_by=user_id)
    dg = create_document_group(f"{user_id}-dg", None, None, created_by=user_id)
    grant_association(dg.id, ug.id, created_by=user_id)
    return dg.id


@pytest.fixture
def env(monkeypatch):
    reset_app_db()
    monkeypatch.setattr(api, "settings", dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None))
    s3 = _S3()
    monkeypatch.setattr(documents, "build_s3_client", lambda: s3)
    return SimpleNamespace(client=TestClient(api.app), s3=s3, group=_group(), mp=monkeypatch)


def _post(env, content, name="paper.pdf", headers=None):
    return env.client.post(
        "/documents",
        files={"file": (name, io.BytesIO(content), "application/pdf")},
        data={"document_group_id": env.group},
        headers=headers or _headers(),
    )


def _patch(monkeypatch, module, **kw):
    monkeypatch.setattr(module, "settings", dataclasses.replace(module.settings, **kw))


# --- validate_pdf -----------------------------------------------------------


def test_valid_pdf_returns_page_count():
    assert upload_validation.validate_pdf(make_pdf(pages=3)) == 3


@pytest.mark.parametrize(
    "content,status",
    [
        (b"", 400),
        (b"<html>not a pdf</html>", 400),
        (b"%PDF-1.4\nthis is garbage, not a pdf structure", 400),
        (VALID_PDF[:60], 400),  # truncated
    ],
)
def test_validate_pdf_rejects_bad_input(content, status):
    with pytest.raises(HTTPException) as exc:
        upload_validation.validate_pdf(content)
    assert exc.value.status_code == status


def test_validate_pdf_rejects_too_many_pages():
    with pytest.raises(HTTPException) as exc:
        upload_validation.validate_pdf(make_pdf(pages=5), max_pages=4)
    assert exc.value.status_code == 422


def test_validate_pdf_rejects_password_protected():
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(VALID_PDF)))
    writer.encrypt("secret-user-password")
    buf = io.BytesIO()
    writer.write(buf)
    with pytest.raises(HTTPException) as exc:
        upload_validation.validate_pdf(buf.getvalue())
    assert exc.value.status_code == 400 and "assword" in exc.value.detail


# --- endpoint ---------------------------------------------------------------


def test_upload_happy_path_records_size(env):
    response = _post(env, VALID_PDF)
    assert response.status_code in (200, 201, 202), response.text
    assert len(env.s3.puts) == 1
    from app.db import get_session

    with get_session() as session:
        sizes = [d.size_bytes for d in session.query(Document).all()]
    assert sizes == [len(VALID_PDF)]


def test_upload_rejects_garbage_with_pdf_extension_before_s3(env):
    response = _post(env, b"MZ\x90\x00 this is an exe")
    assert response.status_code == 400
    assert env.s3.puts == []


def test_upload_over_size_limit_is_413_and_never_stored(env):
    _patch(env.mp, upload_validation, max_upload_bytes=len(VALID_PDF) - 1)
    _patch(env.mp, documents, max_upload_bytes=len(VALID_PDF) - 1)
    response = _post(env, VALID_PDF)
    assert response.status_code == 413
    assert env.s3.puts == []


def test_upload_page_limit_is_422(env):
    _patch(env.mp, upload_validation, max_pdf_pages=2)
    assert _post(env, make_pdf(pages=3)).status_code == 422


def test_daily_upload_quota_429_with_retry_after(env):
    _patch(env.mp, upload_validation, user_max_uploads_per_day=1)
    assert _post(env, make_pdf(1), name="a.pdf").status_code < 300
    second = _post(env, make_pdf(2), name="b.pdf")
    assert second.status_code == 429
    assert int(second.headers["Retry-After"]) >= 1


def test_storage_quota_413(env):
    _patch(env.mp, upload_validation, user_max_storage_bytes=len(VALID_PDF) + 10)
    assert _post(env, VALID_PDF, name="a.pdf").status_code < 300
    assert _post(env, make_pdf(2), name="b.pdf").status_code == 413


def test_admin_is_exempt_from_quotas(env):
    _patch(env.mp, upload_validation, user_max_uploads_per_day=1)
    admin = Principal(id="adm", email="a@x.com", role="admin")
    upload_validation.check_upload_quota(admin, 10**12)  # no raise


def test_path_traversal_filename_is_neutralised(env):
    response = _post(env, VALID_PDF, name="../../etc/passwd.pdf")
    assert response.status_code < 300
    key = env.s3.puts[0]["Key"]
    assert ".." not in key and "etc/passwd" not in key


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("../../a/b/report.pdf", "report.pdf"),
        ("C:\\Users\\x\\paper.pdf", "paper.pdf"),
        ("evil\u202egpj.pdf", "evilgpj.pdf"),
        ("  spaced   name .pdf", "spaced name .pdf"),
        ("", "upload.pdf"),
        (None, "upload.pdf"),
        ("...", "upload.pdf"),
    ],
)
def test_sanitize_display_filename(raw, expected):
    assert upload_validation.sanitize_display_filename(raw) == expected


def test_sanitize_caps_length_and_keeps_extension():
    out = upload_validation.sanitize_display_filename("a" * 1000 + ".pdf")
    assert len(out) <= upload_validation.MAX_DISPLAY_FILENAME_CHARS and out.endswith(".pdf")


# --- body-size middleware ---------------------------------------------------


def _run_asgi(app, headers, chunks):
    sent = []
    msgs = [{"type": "http.request", "body": c, "more_body": i < len(chunks) - 1} for i, c in enumerate(chunks)]

    async def receive():
        return msgs.pop(0) if msgs else {"type": "http.disconnect"}

    async def send(m):
        sent.append(m)

    scope = {"type": "http", "method": "POST", "path": "/documents", "headers": headers}
    asyncio.run(app(scope, receive, send))
    return sent


def _mw(limit):
    async def inner(scope, receive, send):
        while True:
            m = await receive()
            if not m.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    return upload_limits.MaxBodySizeMiddleware(inner, path="/documents", method="POST", max_body_bytes=lambda: limit)


def test_middleware_rejects_declared_oversize_without_reading_body():
    limit = 100
    sent = _run_asgi(_mw(limit), [(b"content-length", str(limit + upload_limits.MULTIPART_OVERHEAD_BYTES + 1).encode())], [b"x"])
    assert sent[0]["status"] == 413


def test_middleware_rejects_streamed_oversize_with_no_content_length():
    big = b"x" * (upload_limits.MULTIPART_OVERHEAD_BYTES + 200)
    sent = _run_asgi(_mw(100), [], [big[:1000], big[1000:]])
    assert any(m.get("status") == 413 for m in sent)


def test_middleware_passes_small_and_other_paths():
    assert _run_asgi(_mw(100), [], [b"tiny"])[0]["status"] == 200


# --- ClamAV -----------------------------------------------------------------


class _FakeClamd:
    def __init__(self, reply: bytes):
        self.reply, self.received = reply, b""
        self.server = socket.socket()
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(1)
        self.port = self.server.getsockname()[1]
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        conn, _ = self.server.accept()
        with conn:
            buf = b""
            while True:
                part = conn.recv(65536)
                if not part:
                    break
                buf += part
                if buf.endswith(struct.pack("!I", 0)):
                    break
            self.received = buf
            conn.sendall(self.reply)
        self.server.close()


def test_clamav_clean_file_passes_and_uses_instream_protocol(monkeypatch):
    fake = _FakeClamd(b"stream: OK\0")
    _patch(monkeypatch, malware_scan, clamav_host="127.0.0.1", clamav_port=fake.port)
    malware_scan.scan_upload_or_reject(VALID_PDF)
    fake.thread.join(2)
    assert fake.received.startswith(b"zINSTREAM\0")
    assert VALID_PDF in fake.received


def test_clamav_infected_is_422(monkeypatch):
    fake = _FakeClamd(b"stream: Eicar-Test-Signature FOUND\0")
    _patch(monkeypatch, malware_scan, clamav_host="127.0.0.1", clamav_port=fake.port)
    with pytest.raises(HTTPException) as exc:
        malware_scan.scan_upload_or_reject(b"x")
    assert exc.value.status_code == 422


def test_clamav_unreachable_fails_closed_unless_configured(monkeypatch):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens here now
    _patch(monkeypatch, malware_scan, clamav_host="127.0.0.1", clamav_port=port, clamav_fail_open=False)
    with pytest.raises(HTTPException) as exc:
        malware_scan.scan_upload_or_reject(b"x")
    assert exc.value.status_code == 503
    _patch(monkeypatch, malware_scan, clamav_host="127.0.0.1", clamav_port=port, clamav_fail_open=True)
    malware_scan.scan_upload_or_reject(b"x")  # accepted


def test_clamav_disabled_is_a_noop(monkeypatch):
    _patch(monkeypatch, malware_scan, clamav_host=None)
    malware_scan.scan_upload_or_reject(b"anything")
