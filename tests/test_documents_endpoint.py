import dataclasses
import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api
from app import outbox
from app.auth import create_access_token
from app.document_groups import create_document_group, grant_association
from app.rate_limit import key_id_for
from app.routers import documents
from app.user_groups import add_member, create_user_group
from tests.conftest import reset_app_db
from tests.pdf_helpers import VALID_PDF


def disable_auth_gates(monkeypatch):
    disabled = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled)


def _bearer_for(user_id: str, role: str = "user") -> dict:
    user = SimpleNamespace(id=user_id, email=f"{user_id}@example.com", role=role)
    return {"Authorization": f"Bearer {create_access_token(user)}"}


def _grant_access(*user_ids: str, group_name: str = "shared") -> str:
    """Creates one Document Group with an active association to a fresh
    User Group that every given user_id is an active member of - the
    minimum access-control setup POST /documents and GET /documents now
    require (ACCESS_CONTROL_DESIGN.md sec.4). Returns the document_group_id."""
    owner, *rest = user_ids
    if owner.startswith("service:"):
        # A service principal can't own or manage groups (it has no users
        # row) - an admin creates the groups and adds it as a member, which
        # is the only way one gets access in production.
        rest = [owner, *rest]
        owner = "group-admin"
    user_group = create_user_group(f"{group_name}-user-group-{owner}", None, owner_id=owner, created_by=owner)
    for user_id in rest:
        add_member(user_group.id, user_id, owner, actor_is_admin=True)
    document_group = create_document_group(f"{group_name}-docs-{owner}", None, None, created_by=owner)
    grant_association(document_group.id, user_group.id, created_by=owner)
    return document_group.id


class _FakeS3Client:
    def __init__(self):
        self.put_object_calls = []
        self.delete_object_calls = []

    def put_object(self, **kwargs):
        self.put_object_calls.append(kwargs)

    def delete_object(self, **kwargs):
        self.delete_object_calls.append(kwargs)


@pytest.fixture
def client(monkeypatch):
    reset_app_db()
    disable_auth_gates(monkeypatch)
    return TestClient(api.app)


def test_upload_document_rejects_non_pdf(client, monkeypatch):
    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    group_id = _grant_access("user-a")

    response = client.post(
        "/documents",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
        data={"document_group_id": group_id},
        headers=_bearer_for("user-a"),
    )

    assert response.status_code == 400


def test_upload_document_requires_document_group_id(client, monkeypatch):
    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())

    response = client.post(
        "/documents",
        files={"file": ("paper.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        headers=_bearer_for("user-a"),
    )

    assert response.status_code == 422


def test_upload_document_rejects_unknown_document_group(client, monkeypatch):
    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())

    response = client.post(
        "/documents",
        files={"file": ("paper.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": "does-not-exist"},
        headers=_bearer_for("user-a"),
    )

    assert response.status_code == 404


def test_upload_document_rejects_a_group_with_no_active_association(client, monkeypatch):
    """A Document Group that exists but grants no User Group of user-a's
    any access must reject the upload (403), not silently succeed."""
    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    unrelated_group_id = _grant_access("someone-else")

    response = client.post(
        "/documents",
        files={"file": ("paper.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": unrelated_group_id},
        headers=_bearer_for("user-a"),
    )

    assert response.status_code == 403


def test_upload_document_puts_to_s3_and_creates_a_document_row(client, monkeypatch):
    fake_s3 = _FakeS3Client()
    monkeypatch.setattr(documents, "build_s3_client", lambda: fake_s3)
    group_id = _grant_access("user-a")

    response = client.post(
        "/documents",
        files={"file": ("paper.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": group_id},
        headers=_bearer_for("user-a"),
    )

    assert response.status_code == 201
    body = response.json()
    assert body["original_filename"] == "paper.pdf"
    assert body["status"] == "uploaded"
    assert body["object_key"].endswith("_paper.pdf")
    assert body["document_group_id"] == group_id

    assert len(fake_s3.put_object_calls) == 1
    assert fake_s3.put_object_calls[0]["Key"] == body["object_key"]
    assert fake_s3.put_object_calls[0]["Bucket"] == api.settings.s3_bucket_name


def test_upload_document_sanitizes_path_traversal_in_filename(client, monkeypatch):
    fake_s3 = _FakeS3Client()
    monkeypatch.setattr(documents, "build_s3_client", lambda: fake_s3)
    group_id = _grant_access("user-a")

    response = client.post(
        "/documents",
        files={"file": ("../../etc/passwd.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": group_id},
        headers=_bearer_for("user-a"),
    )

    assert response.status_code == 201
    object_key = response.json()["object_key"]
    assert "/" not in object_key
    assert ".." not in object_key


def test_list_documents_scopes_to_reachable_document_groups(client, monkeypatch):
    """A plain member's document visibility is tied to Document Group
    association, not who personally uploaded a file (ACCESS_CONTROL_DESIGN.md
    sec.4) - two users sharing a group both see the same documents, and a
    user with no access to a group sees none of its documents."""
    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    shared_group = _grant_access("user-a", "user-b", group_name="shared")
    other_group = _grant_access("user-c", group_name="other")

    client.post(
        "/documents",
        files={"file": ("a.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": shared_group},
        headers=_bearer_for("user-a"),
    )
    client.post(
        "/documents",
        files={"file": ("c.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": other_group},
        headers=_bearer_for("user-c"),
    )

    response_a = client.get("/documents", headers=_bearer_for("user-a"))
    # user-b never uploaded anything, but shares user-a's Document Group
    response_b = client.get("/documents", headers=_bearer_for("user-b"))
    response_c = client.get("/documents", headers=_bearer_for("user-c"))

    assert [d["original_filename"] for d in response_a.json()] == ["a.pdf"]
    assert [d["original_filename"] for d in response_b.json()] == ["a.pdf"]
    assert [d["original_filename"] for d in response_c.json()] == ["c.pdf"]


def test_get_document_returns_404_for_a_user_with_no_group_access(client, monkeypatch):
    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    shared_group = _grant_access("user-a", "user-b")
    _grant_access("user-c")  # # a different, unrelated group

    upload = client.post(
        "/documents",
        files={"file": ("a.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": shared_group},
        headers=_bearer_for("user-a"),
    )
    document_id = upload.json()["id"]

    own_response = client.get(f"/documents/{document_id}", headers=_bearer_for("user-a"))
    shared_response = client.get(f"/documents/{document_id}", headers=_bearer_for("user-b"))
    other_response = client.get(f"/documents/{document_id}", headers=_bearer_for("user-c"))

    assert own_response.status_code == 200
    assert shared_response.status_code == 200
    assert other_response.status_code == 404


def test_get_document_returns_404_for_unknown_id(client):
    response = client.get("/documents/does-not-exist", headers=_bearer_for("user-a"))
    assert response.status_code == 404


def test_stream_document_events_replays_history_and_terminates_on_done(client, monkeypatch):
    from app.doc_status import update_status

    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    monkeypatch.setattr(documents, "DOCUMENT_STREAM_POLL_INTERVAL_S", 0.0)
    group_id = _grant_access("user-a")

    upload = client.post(
        "/documents",
        files={"file": ("a.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": group_id},
        headers=_bearer_for("user-a"),
    )
    body = upload.json()
    document_id, object_key = body["id"], body["object_key"]

    update_status(object_key, "parsing")
    update_status(object_key, "done")

    response = client.get(f"/documents/{document_id}/events/stream", headers=_bearer_for("user-a"))

    assert response.status_code == 200
    lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
    stages = [line[len("data: "):] for line in lines]
    assert any('"stage": "uploaded"' in s for s in stages)
    assert any('"stage": "parsing"' in s for s in stages)
    assert any('"stage": "done"' in s for s in stages)
    assert stages[-1] == '{"done": true}'


def test_stream_document_events_rejects_a_user_with_no_group_access(client, monkeypatch):
    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    group_id = _grant_access("user-a")
    _grant_access("user-b")

    upload = client.post(
        "/documents",
        files={"file": ("a.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": group_id},
        headers=_bearer_for("user-a"),
    )
    document_id = upload.json()["id"]

    response = client.get(f"/documents/{document_id}/events/stream", headers=_bearer_for("user-b"))
    assert response.status_code == 404


def test_stream_document_events_accepts_token_query_param_for_eventsource(client, monkeypatch):
    """EventSource can't set custom headers - see app.auth.get_current_principal's
    docstring - so the SSE route must also accept ?token=<jwt>."""
    from app.auth import create_access_token as _create_token

    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    monkeypatch.setattr(documents, "DOCUMENT_STREAM_POLL_INTERVAL_S", 0.0)
    group_id = _grant_access("user-a")

    upload = client.post(
        "/documents",
        files={"file": ("a.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": group_id},
        headers=_bearer_for("user-a"),
    )
    document_id = upload.json()["id"]
    object_key = upload.json()["object_key"]

    from app.doc_status import update_status

    update_status(object_key, "done")

    token = _create_token(SimpleNamespace(id="user-a", email="user-a@example.com", role="user"))
    response = client.get(f"/documents/{document_id}/events/stream?token={token}")

    assert response.status_code == 200


# --- Regression tests for the review-found bugs fixed in this same change ---


def test_upload_document_rejects_pdf_named_file_with_non_pdf_content(client, monkeypatch):
    """The .pdf-suffix check alone is trivially bypassable by naming any
    file *.pdf - a magic-byte check on the actual content is required too."""
    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    group_id = _grant_access("user-a")

    response = client.post(
        "/documents",
        files={"file": ("fake.pdf", io.BytesIO(b"<html>not a pdf</html>"), "application/pdf")},
        data={"document_group_id": group_id},
        headers=_bearer_for("user-a"),
    )

    assert response.status_code == 400


def test_service_role_caller_can_list_and_fetch_its_own_upload(monkeypatch):
    """Regression test: previously, upload_document stored owner_user_id=
    None for an X-API-Key ('service') caller while list/get filtered on the
    caller's non-null principal.id, so a service caller could upload a
    document and then never see it again via GET /documents or
    GET /documents/{id}. The service principal is still subject to the same
    access-control chain as anyone else (ACCESS_CONTROL_DESIGN.md sec.5),
    so it needs a real grant too - keyed by its stable synthetic id."""
    import app.auth as auth_module

    reset_app_db()
    configured = dataclasses.replace(api.settings, api_key="a-service-key", api_rate_limit_per_minute=0)
    monkeypatch.setattr(api, "settings", configured)
    monkeypatch.setattr(auth_module, "settings", configured)
    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())

    service_principal_id = f"service:{key_id_for('a-service-key')}"
    group_id = _grant_access(service_principal_id)

    client = TestClient(api.app)
    headers = {"X-API-Key": "a-service-key"}

    upload = client.post(
        "/documents",
        files={"file": ("a.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": group_id},
        headers=headers,
    )
    assert upload.status_code == 201
    document_id = upload.json()["id"]

    list_response = client.get("/documents", headers=headers)
    get_response = client.get(f"/documents/{document_id}", headers=headers)

    assert [d["id"] for d in list_response.json()] == [document_id]
    assert get_response.status_code == 200


def test_stream_document_events_continues_past_a_transient_failure_to_eventual_done(client, monkeypatch):
    """Regression test: worker.py's own design retries a failed message via
    SQS redelivery rather than treating one failure as final, but the
    stream used to close permanently on the first 'failed' event it saw -
    even when a later, successful 'done' already existed right behind it."""
    from app.doc_status import update_status

    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    monkeypatch.setattr(documents, "DOCUMENT_STREAM_POLL_INTERVAL_S", 0.0)
    group_id = _grant_access("user-a")

    upload = client.post(
        "/documents",
        files={"file": ("a.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": group_id},
        headers=_bearer_for("user-a"),
    )
    body = upload.json()
    document_id, object_key = body["id"], body["object_key"]

    update_status(object_key, "failed", detail="transient error")
    update_status(object_key, "parsing")  # SQS redelivered the message, retry restarted
    update_status(object_key, "done")

    response = client.get(f"/documents/{document_id}/events/stream", headers=_bearer_for("user-a"))

    assert response.status_code == 200
    data_lines = [line[len("data: "):] for line in response.text.splitlines() if line.startswith("data: ")]
    assert any('"stage": "failed"' in line for line in data_lines)
    assert any('"stage": "done"' in line for line in data_lines)
    assert data_lines[-1] == '{"done": true}'


def test_stream_document_events_route_is_a_genuine_async_generator():
    """Locks in the fix for the shared-threadpool-exhaustion finding: a
    plain sync generator handed to StreamingResponse is dispatched through
    the same anyio thread-pool limiter every other sync-def route uses, so
    a long-lived polling stream could starve unrelated requests. An async
    generator is awaited directly on the event loop instead."""
    import inspect

    assert inspect.iscoroutinefunction(documents.stream_document_events)


# --- Deletion (ACCESS_CONTROL_DESIGN.md sec.4) -----------------------


def _upload(client, group_id, user_id, filename="a.pdf"):
    upload = client.post(
        "/documents",
        files={"file": (filename, io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": group_id},
        headers=_bearer_for(user_id),
    )
    return upload.json()


def test_delete_document_rejects_while_processing_is_not_terminal(client, monkeypatch):
    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    group_id = _grant_access("user-a")
    document = _upload(client, group_id, "user-a")

    response = client.delete(f"/documents/{document['id']}", headers=_bearer_for("user-a"))
    assert response.status_code == 400


def test_delete_document_rejects_a_non_uploader_non_admin(client, monkeypatch):
    from app.doc_status import update_status

    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    group_id = _grant_access("user-a", "user-b")
    document = _upload(client, group_id, "user-a")
    update_status(document["object_key"], "done")

    response = client.delete(f"/documents/{document['id']}", headers=_bearer_for("user-b"))
    assert response.status_code == 403


def _stub_vector_purge(monkeypatch) -> list[str]:
    """Replaces the outbox's Qdrant step (the other steps - S3 via the fake
    below, and the Postgres-backed tables/graph/signature - run for real)."""
    calls: list[str] = []
    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_VECTORS, lambda key: calls.append(key))
    return calls


def test_delete_document_removes_qdrant_points_s3_object_and_sql_rows(client, monkeypatch):
    from app.doc_status import get_document, update_status

    fake_s3 = _FakeS3Client()
    monkeypatch.setattr(documents, "build_s3_client", lambda: fake_s3)
    monkeypatch.setattr(outbox, "build_s3_client", lambda: fake_s3)
    qdrant_delete_calls = _stub_vector_purge(monkeypatch)

    group_id = _grant_access("user-a")
    document = _upload(client, group_id, "user-a")
    update_status(document["object_key"], "done")

    response = client.delete(f"/documents/{document['id']}", headers=_bearer_for("user-a"))

    assert response.status_code == 204
    assert qdrant_delete_calls == [document["object_key"]]
    assert fake_s3.delete_object_calls == [{"Bucket": api.settings.s3_bucket_name, "Key": document["object_key"]}]
    assert get_document(document["id"]) is None
    # Every owed step ran, so nothing is left waiting.
    assert outbox.status()["pending"] == 0


def test_delete_document_succeeds_and_defers_cleanup_when_a_store_is_down(client, monkeypatch):
    """The delete is decided in Postgres; if Qdrant is unreachable right now
    the user still gets their 204, the cleanup stays queued (with the error),
    and the runner finishes it once Qdrant is back."""
    from app.doc_status import get_document, update_status

    fake_s3 = _FakeS3Client()
    monkeypatch.setattr(documents, "build_s3_client", lambda: fake_s3)
    monkeypatch.setattr(outbox, "build_s3_client", lambda: fake_s3)
    qdrant_up = {"value": False}
    purged: list[str] = []

    def purge_vectors(key):
        if not qdrant_up["value"]:
            raise ConnectionError("qdrant down")
        purged.append(key)

    monkeypatch.setitem(outbox.HANDLERS, outbox.ACTION_PURGE_VECTORS, purge_vectors)

    group_id = _grant_access("user-a")
    document = _upload(client, group_id, "user-a")
    update_status(document["object_key"], "done")

    response = client.delete(f"/documents/{document['id']}", headers=_bearer_for("user-a"))

    assert response.status_code == 204
    assert get_document(document["id"]) is None
    snapshot = outbox.status()
    assert snapshot["pending"] == 1  # only the vector purge is still owed
    assert fake_s3.delete_object_calls  # the independent steps were not blocked by it

    qdrant_up["value"] = True
    _make_outbox_due()
    outbox.drain()

    assert purged == [document["object_key"]]
    assert outbox.status()["pending"] == 0


def _make_outbox_due() -> None:
    """Skips the retry backoff, as if time had passed."""
    from app.db import get_session
    from app.models import CleanupOutbox

    with get_session() as session:
        session.query(CleanupOutbox).update({"available_at": CleanupOutbox.created_at, "locked_until": None})


def test_delete_document_by_admin_bumps_content_version(client, monkeypatch):
    from app.doc_status import get_document, update_status
    from app.document_groups import get_document_group

    fake_s3 = _FakeS3Client()
    monkeypatch.setattr(documents, "build_s3_client", lambda: fake_s3)
    monkeypatch.setattr(outbox, "build_s3_client", lambda: fake_s3)
    _stub_vector_purge(monkeypatch)

    group_id = _grant_access("user-a")
    document = _upload(client, group_id, "user-a")
    update_status(document["object_key"], "done")
    before_version = get_document_group(group_id).content_version

    response = client.delete(f"/documents/{document['id']}", headers=_bearer_for("admin-1", role="admin"))

    assert response.status_code == 204
    assert get_document_group(group_id).content_version == before_version + 1
