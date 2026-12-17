import dataclasses
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api
from app.auth import create_access_token
from app.routers import admin, documents
from app.document_groups import create_document_group, grant_association
from app.models import CallCost
from app.query_sessions import create_session
from app.user_groups import create_user_group
from app.users import create_user
from tests.conftest import reset_app_db
from tests.pdf_helpers import VALID_PDF


def _grant_upload_access(user_id: str) -> str:
    """Creates a personal User Group for user_id with an active grant to a
    fresh Document group, returning that document_group_id - the minimum
    access-control setup POST /documents now requires (ACCESS_CONTROL_DESIGN.md
    sec.4)."""
    user_group = create_user_group(f"{user_id}-group", None, owner_id=user_id, created_by=user_id)
    document_group = create_document_group(f"{user_id}-docs", None, None, created_by=user_id)
    grant_association(document_group.id, user_group.id, created_by=user_id)
    return document_group.id


def _disable_auth_gates(monkeypatch):
    disabled = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled)


def _bearer_for(user_id: str, role: str = "user") -> dict:
    user = SimpleNamespace(id=user_id, email=f"{user_id}@example.com", role=role)
    return {"Authorization": f"Bearer {create_access_token(user)}"}


def _bearer_for_real_admin(email: str) -> dict:
    """Unlike _bearer_for (a synthetic JWT with no matching User row -
    fine for testing the 403-if-not-admin gate, which only inspects the
    JWT claim), the "last active admin" guard on PATCH /admin/users/{id}
    needs a REAL row to count against, so tests exercising it must create
    one first."""
    user = create_user(email, "password123", role="admin")
    return _bearer_for(user.id, role="admin"), user.id


@pytest.fixture
def client(monkeypatch):
    reset_app_db()
    _disable_auth_gates(monkeypatch)
    return TestClient(api.app)


ADMIN_ROUTES = [
    ("GET", "/admin/users"),
    ("POST", "/admin/users"),
    ("PATCH", "/admin/users/some-id"),
    ("GET", "/admin/documents"),
    ("GET", "/admin/sessions"),
    ("GET", "/admin/costs"),
]


@pytest.mark.parametrize("method,path", ADMIN_ROUTES)
def test_non_admin_gets_403_on_every_admin_route(client, method, path):
    response = client.request(method, path, json={}, headers=_bearer_for("regular-user", role="user"))
    assert response.status_code == 403


def test_admin_can_create_a_user_and_that_user_can_immediately_log_in(client):
    create = client.post(
        "/admin/users",
        json={"email": "new-user@example.com", "password": "correct-horse-battery", "role": "user"},
        headers=_bearer_for("admin-1", role="admin"),
    )
    assert create.status_code == 201
    assert create.json()["email"] == "new-user@example.com"
    assert create.json()["is_active"] is True

    login = client.post("/auth/login", json={"email": "new-user@example.com", "password": "correct-horse-battery"})
    assert login.status_code == 200


def test_admin_create_user_does_not_auto_create_any_group(client):
    from app.models import DocumentGroup, UserGroup
    from app.db import get_session

    admin_headers = _bearer_for("admin-1", role="admin")
    create = client.post(
        "/admin/users", json={"email": "solo@example.com", "password": "password123"}, headers=admin_headers
    )
    assert create.status_code == 201

    with get_session() as session:
        assert session.query(UserGroup).count() == 0
        assert session.query(DocumentGroup).filter(DocumentGroup.owner_id == create.json()["id"]).count() == 0
    assert client.get("/admin/user-groups", headers=admin_headers).json() == []


def test_admin_create_user_with_a_named_group_adds_membership_without_creating_a_group(client):
    from app.user_groups import create_user_group, list_my_groups

    admin_headers = _bearer_for("admin-1", role="admin")
    group = create_user_group("Team", None, owner_id="admin-1", created_by="admin-1")
    create = client.post(
        "/admin/users",
        json={"email": "joiner@example.com", "password": "password123", "user_group_id": group.id},
        headers=admin_headers,
    )
    assert create.status_code == 201
    assert [g.id for g in list_my_groups(create.json()["id"])] == [group.id]
    assert len(client.get("/admin/user-groups", headers=admin_headers).json()) == 1


def test_admin_create_user_rejects_duplicate_email(client):
    admin_headers = _bearer_for("admin-1", role="admin")
    client.post("/admin/users", json={"email": "dup@example.com", "password": "password123"}, headers=admin_headers)

    response = client.post(
        "/admin/users", json={"email": "dup@example.com", "password": "password456"}, headers=admin_headers
    )
    assert response.status_code == 409


def test_admin_can_list_all_users(client):
    admin_headers = _bearer_for("admin-1", role="admin")
    client.post("/admin/users", json={"email": "a@example.com", "password": "password123"}, headers=admin_headers)
    client.post("/admin/users", json={"email": "b@example.com", "password": "password123"}, headers=admin_headers)

    response = client.get("/admin/users", headers=admin_headers)
    emails = {u["email"] for u in response.json()}
    assert {"a@example.com", "b@example.com"}.issubset(emails)


def test_admin_can_disable_a_user_and_login_then_fails(client):
    admin_headers = _bearer_for("admin-1", role="admin")
    created = client.post(
        "/admin/users", json={"email": "todisable@example.com", "password": "password123"}, headers=admin_headers
    ).json()

    patch_response = client.patch(f"/admin/users/{created['id']}", json={"is_active": False}, headers=admin_headers)
    assert patch_response.status_code == 200
    assert patch_response.json()["is_active"] is False

    login = client.post("/auth/login", json={"email": "todisable@example.com", "password": "password123"})
    assert login.status_code == 401


def test_admin_can_promote_a_user_to_admin(client):
    admin_headers = _bearer_for("admin-1", role="admin")
    created = client.post(
        "/admin/users", json={"email": "promote@example.com", "password": "password123"}, headers=admin_headers
    ).json()

    response = client.patch(f"/admin/users/{created['id']}", json={"role": "admin"}, headers=admin_headers)
    assert response.status_code == 200
    assert response.json()["role"] == "admin"


def test_admin_cannot_demote_the_last_active_admin(client):
    admin_headers, admin_id = _bearer_for_real_admin("only-admin@example.com")
    response = client.patch(f"/admin/users/{admin_id}", json={"role": "user"}, headers=admin_headers)
    assert response.status_code == 400


def test_admin_cannot_deactivate_the_last_active_admin(client):
    admin_headers, admin_id = _bearer_for_real_admin("only-admin@example.com")
    response = client.patch(f"/admin/users/{admin_id}", json={"is_active": False}, headers=admin_headers)
    assert response.status_code == 400


def test_two_admins_cannot_cross_demote_down_to_zero_active_admins(client):
    """Regression test: the guard used to only compare the PATCH target to
    the CALLER's own id, so two distinct admins demoting/deactivating each
    other (never their own account) could reach zero active admins with
    neither individual call ever tripping it."""
    admin_a_headers, admin_a_id = _bearer_for_real_admin("admin-a@example.com")
    admin_b_headers, admin_b_id = _bearer_for_real_admin("admin-b@example.com")

    # A demotes B - two admins remain active at this point, so it's allowed.
    first = client.patch(f"/admin/users/{admin_b_id}", json={"role": "user"}, headers=admin_a_headers)
    assert first.status_code == 200

    # A role change now also ends the user's sessions, so B's ORIGINAL token
    # (still claiming role=admin) is dead on arrival - the first line of defence.
    original_token_attempt = client.patch(
        f"/admin/users/{admin_a_id}", json={"role": "user"}, headers=admin_b_headers
    )
    assert original_token_attempt.status_code == 401

    # The guard must still hold if a stale admin claim DOES get through - e.g.
    # revocation fails open while Redis is unreachable. Simulate that with a
    # token minted for B after the demotion that still says role=admin: only ONE
    # active admin (A) remains, so demoting A must be rejected.
    time.sleep(0.01)  # a token issued after the revocation cutoff (millisecond clock)
    stale_admin_b = {
        "Authorization": "Bearer "
        + create_access_token(SimpleNamespace(id=admin_b_id, email="admin-b@example.com", role="admin"))
    }
    second = client.patch(f"/admin/users/{admin_a_id}", json={"role": "user"}, headers=stale_admin_b)
    assert second.status_code == 400

    admin_users = client.get("/admin/users", headers=admin_a_headers).json()
    active_admins = [u for u in admin_users if u["role"] == "admin" and u["is_active"]]
    assert len(active_admins) == 1


def test_admin_can_demote_themselves_when_another_admin_remains_active(client):
    admin_a_headers, admin_a_id = _bearer_for_real_admin("admin-a@example.com")
    _, _ = _bearer_for_real_admin("admin-b@example.com")

    response = client.patch(f"/admin/users/{admin_a_id}", json={"role": "user"}, headers=admin_a_headers)
    assert response.status_code == 200


def test_admin_patch_returns_404_for_unknown_user(client):
    response = client.patch("/admin/users/does-not-exist", json={"role": "admin"}, headers=_bearer_for("admin-1", role="admin"))
    assert response.status_code == 404


def test_admin_documents_view_spans_multiple_owners(client, monkeypatch):
    class _FakeS3Client:
        def put_object(self, **kwargs):
            pass

    import io

    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())

    group_a = _grant_upload_access("user-a")
    group_b = _grant_upload_access("user-b")
    client.post(
        "/documents",
        files={"file": ("a.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": group_a},
        headers=_bearer_for("user-a"),
    )
    client.post(
        "/documents",
        files={"file": ("b.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": group_b},
        headers=_bearer_for("user-b"),
    )

    response = client.get("/admin/documents", headers=_bearer_for("admin-1", role="admin"))
    filenames = {d["original_filename"] for d in response.json()}
    assert filenames == {"a.pdf", "b.pdf"}


def test_admin_sessions_view_spans_multiple_owners(client):
    client.post("/sessions", json={"title": "a1"}, headers=_bearer_for("user-a"))
    client.post("/sessions", json={"title": "b1"}, headers=_bearer_for("user-b"))

    response = client.get("/admin/sessions", headers=_bearer_for("admin-1", role="admin"))
    titles = {s["title"] for s in response.json()}
    assert {"a1", "b1"}.issubset(titles)


def _insert_call_cost(client_ready, session_id, trace_id, prompt_tokens, completion_tokens, cost_usd):
    from app.db import get_session as get_db_session

    with get_db_session() as db_session:
        db_session.add(
            CallCost(
                trace_id=trace_id,
                session_id=session_id,
                call_type="generation",
                model="gpt-4o-mini",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
            )
        )


def test_admin_costs_aggregates_by_user_day_and_top_sessions_traces(client):
    session_a = create_session("user-a")
    session_b = create_session("user-b")

    _insert_call_cost(client, session_a.id, "trace-a1", 100, 50, 0.01)
    _insert_call_cost(client, session_a.id, "trace-a2", 200, 100, 0.02)
    _insert_call_cost(client, session_b.id, "trace-b1", 300, 150, 0.03)
    # Unattributed: no session at all (e.g. a plain /ask call, or ingestion).
    _insert_call_cost(client, None, "trace-standalone", 50, 10, 0.001)

    response = client.get("/admin/costs", headers=_bearer_for("admin-1", role="admin"))
    assert response.status_code == 200
    body = response.json()

    assert body["total_prompt_tokens"] == 650
    assert body["total_completion_tokens"] == 310
    assert round(body["total_cost_usd"], 5) == round(0.01 + 0.02 + 0.03 + 0.001, 5)

    by_user = {row["owner_user_id"]: row for row in body["by_user"]}
    assert round(by_user["user-a"]["cost_usd"], 5) == 0.03
    assert round(by_user["user-b"]["cost_usd"], 5) == 0.03
    assert None in by_user
    assert round(by_user[None]["cost_usd"], 5) == 0.001

    top_session_ids = [row["session_id"] for row in body["top_sessions"]]
    assert session_b.id in top_session_ids
    assert session_a.id in top_session_ids

    top_trace_ids = [row["trace_id"] for row in body["top_traces"]]
    assert "trace-b1" in top_trace_ids
    # Highest-cost trace should be first.
    assert top_trace_ids[0] == "trace-b1"

    assert len(body["by_day"]) == 1
    assert round(body["by_day"][0]["cost_usd"], 5) == round(0.01 + 0.02 + 0.03 + 0.001, 5)


# --- Regression tests for the review-found bugs fixed in this same change --


def test_create_admin_user_returns_409_not_500_on_concurrent_duplicate_email(client, monkeypatch):
    """Regression test: get_user_by_email (pre-check) and create_user
    (insert) are a check-then-act race - simulate the race by making the
    pre-check miss an email that's about to collide, and confirm the
    insert's IntegrityError is converted to the intended 409, not an
    unhandled 500."""
    admin_headers = _bearer_for("admin-1", role="admin")
    create_user("dup@example.com", "password123")

    monkeypatch.setattr(admin, "get_user_by_email", lambda email: None)

    response = client.post(
        "/admin/users", json={"email": "dup@example.com", "password": "password456"}, headers=admin_headers
    )
    assert response.status_code == 409


def test_create_admin_user_rejects_malformed_email(client):
    response = client.post(
        "/admin/users",
        json={"email": "not-an-email", "password": "password123"},
        headers=_bearer_for("admin-1", role="admin"),
    )
    assert response.status_code == 422


def test_admin_documents_view_includes_owner_user_id(client, monkeypatch):
    import io

    class _FakeS3Client:
        def put_object(self, **kwargs):
            pass

    monkeypatch.setattr(documents, "build_s3_client", lambda: _FakeS3Client())
    group_a = _grant_upload_access("user-a")
    client.post(
        "/documents",
        files={"file": ("a.pdf", io.BytesIO(VALID_PDF), "application/pdf")},
        data={"document_group_id": group_a},
        headers=_bearer_for("user-a"),
    )

    response = client.get("/admin/documents", headers=_bearer_for("admin-1", role="admin"))
    assert response.json()[0]["owner_user_id"] == "user-a"


def test_admin_sessions_view_includes_owner_user_id(client):
    client.post("/sessions", json={"title": "a1"}, headers=_bearer_for("user-a"))

    response = client.get("/admin/sessions", headers=_bearer_for("admin-1", role="admin"))
    assert response.json()[0]["owner_user_id"] == "user-a"


def test_eval_run_requires_admin(client):
    response = client.post("/admin/eval/run", headers=_bearer_for("regular-user", role="user"))
    assert response.status_code == 403


def test_eval_run_triggers_run_all_once_in_background(client, monkeypatch):
    calls = []
    monkeypatch.setattr(admin, "_run_eval_in_background", lambda: calls.append(True))

    response = client.post("/admin/eval/run", headers=_bearer_for("admin-1", role="admin"))

    assert response.status_code == 202
    assert response.json() == {"status": "started"}
    # BackgroundTasks run after the response is sent, but TestClient's
    # in-process ASGI transport executes them synchronously before
    # client.post() returns - no need to poll/wait here.
    assert calls == [True]


def test_admin_costs_reports_total_counts_beyond_the_top_n_limit(client):
    """Regression test: top_sessions/top_traces are capped at 10 with no
    way to tell "there are only 10" from "these are just the top 10 of
    many more" - total_sessions_with_cost/total_traces_with_cost now carry
    that signal."""
    for i in range(15):
        session = create_session(f"user-{i}")
        _insert_call_cost(client, session.id, f"trace-{i}", 10, 5, 0.001)

    response = client.get("/admin/costs", headers=_bearer_for("admin-1", role="admin"))
    body = response.json()

    assert len(body["top_sessions"]) == 10
    assert len(body["top_traces"]) == 10
    assert body["total_sessions_with_cost"] == 15
    assert body["total_traces_with_cost"] == 15
