import dataclasses
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api
from app.auth import create_access_token
from tests.conftest import reset_app_db


def _disable_auth_gates(monkeypatch):
    disabled = dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None)
    monkeypatch.setattr(api, "settings", disabled)


def _bearer_for(user_id: str, role: str = "user") -> dict:
    user = SimpleNamespace(id=user_id, email=f"{user_id}@example.com", role=role)
    return {"Authorization": f"Bearer {create_access_token(user)}"}


@pytest.fixture
def client(monkeypatch):
    reset_app_db()
    _disable_auth_gates(monkeypatch)
    return TestClient(api.app)


# --- User Groups -------------------------------------------------------------


def test_create_user_group_makes_the_caller_its_owner(client):
    response = client.post("/user-groups", json={"name": "Team A"}, headers=_bearer_for("user-a"))
    assert response.status_code == 201
    assert response.json()["owner_id"] == "user-a"


def test_create_user_group_rejects_anonymous_callers(monkeypatch):
    reset_app_db()
    monkeypatch.setattr(api, "settings", dataclasses.replace(api.settings, api_rate_limit_per_minute=0, api_key=None))
    client = TestClient(api.app)

    response = client.post("/user-groups", json={"name": "Team A"})
    assert response.status_code == 403


def test_create_user_group_rejects_service_principal(monkeypatch):
    import app.auth as auth_module

    reset_app_db()
    configured = dataclasses.replace(api.settings, api_key="secret-key", api_rate_limit_per_minute=0)
    monkeypatch.setattr(api, "settings", configured)
    monkeypatch.setattr(auth_module, "settings", configured)
    client = TestClient(api.app)

    response = client.post("/user-groups", json={"name": "Team A"}, headers={"X-API-Key": "secret-key"})
    assert response.status_code == 403


def test_list_user_groups_returns_only_the_callers_groups(client):
    client.post("/user-groups", json={"name": "A's group"}, headers=_bearer_for("user-a"))
    client.post("/user-groups", json={"name": "B's group"}, headers=_bearer_for("user-b"))

    response = client.get("/user-groups", headers=_bearer_for("user-a"))
    names = [g["name"] for g in response.json()]
    assert names == ["A's group"]


def test_admin_user_groups_endpoint_lists_every_group(client):
    client.post("/user-groups", json={"name": "A's group"}, headers=_bearer_for("user-a"))
    client.post("/user-groups", json={"name": "B's group"}, headers=_bearer_for("user-b"))

    response = client.get("/admin/user-groups", headers=_bearer_for("admin-1", role="admin"))
    names = {g["name"] for g in response.json()}
    assert names == {"A's group", "B's group"}


def test_get_user_group_detail_forbidden_for_non_owner_non_admin(client):
    created = client.post("/user-groups", json={"name": "Team"}, headers=_bearer_for("user-a")).json()

    own = client.get(f"/user-groups/{created['id']}", headers=_bearer_for("user-a"))
    other = client.get(f"/user-groups/{created['id']}", headers=_bearer_for("user-b"))
    admin = client.get(f"/user-groups/{created['id']}", headers=_bearer_for("admin-1", role="admin"))

    assert own.status_code == 200
    assert own.json()["members"][0]["user_id"] == "user-a"
    assert other.status_code == 403
    assert admin.status_code == 200


def test_update_user_group_allows_owner_and_admin_only(client):
    created = client.post("/user-groups", json={"name": "Team"}, headers=_bearer_for("user-a")).json()

    forbidden = client.patch(f"/user-groups/{created['id']}", json={"name": "New name"}, headers=_bearer_for("user-b"))
    assert forbidden.status_code == 403

    allowed = client.patch(f"/user-groups/{created['id']}", json={"name": "New name"}, headers=_bearer_for("user-a"))
    assert allowed.status_code == 200
    assert allowed.json()["name"] == "New name"


def test_add_and_remove_group_member(client):
    created = client.post("/user-groups", json={"name": "Team"}, headers=_bearer_for("user-a")).json()

    add = client.post(
        f"/user-groups/{created['id']}/members", json={"user_id": "user-b"}, headers=_bearer_for("admin-1", role="admin")
    )
    assert add.status_code == 204

    detail = client.get(f"/user-groups/{created['id']}", headers=_bearer_for("user-a")).json()
    assert {m["user_id"] for m in detail["members"]} == {"user-a", "user-b"}

    # user-b needs another active group first - removing their only one is
    # blocked (ACCESS_CONTROL_DESIGN.md sec.2's "every user belongs to at
    # least one group" invariant).
    client.post("/user-groups", json={"name": "B's own group"}, headers=_bearer_for("user-b"))

    remove = client.delete(f"/user-groups/{created['id']}/members/user-b", headers=_bearer_for("user-a"))
    assert remove.status_code == 204

    detail_after = client.get(f"/user-groups/{created['id']}", headers=_bearer_for("user-a")).json()
    assert {m["user_id"] for m in detail_after["members"]} == {"user-a"}


def test_deactivate_user_group_blocked_when_it_is_someone_only_group(client):
    created = client.post("/user-groups", json={"name": "Team"}, headers=_bearer_for("user-a")).json()
    client.post(
        f"/user-groups/{created['id']}/members", json={"user_id": "user-b"}, headers=_bearer_for("admin-1", role="admin")
    )

    response = client.post(f"/user-groups/{created['id']}/deactivate", headers=_bearer_for("user-a"))
    assert response.status_code == 400


def test_deactivate_user_group_succeeds_once_members_have_another_group(client):
    created = client.post("/user-groups", json={"name": "Team"}, headers=_bearer_for("user-a")).json()
    client.post("/user-groups", json={"name": "A's other group"}, headers=_bearer_for("user-a"))

    response = client.post(f"/user-groups/{created['id']}/deactivate", headers=_bearer_for("user-a"))
    assert response.status_code == 200
    assert response.json()["is_deactivated"] is True


def test_transfer_ownership_by_owner_and_by_admin(client):
    created = client.post("/user-groups", json={"name": "Team"}, headers=_bearer_for("user-a")).json()
    client.post(
        f"/user-groups/{created['id']}/members", json={"user_id": "user-b"}, headers=_bearer_for("admin-1", role="admin")
    )

    response = client.post(
        f"/user-groups/{created['id']}/transfer-ownership", json={"new_owner_id": "user-b"}, headers=_bearer_for("user-a")
    )
    assert response.status_code == 200
    assert response.json()["owner_id"] == "user-b"

    # Now A is a plain member; only the new owner or admin can transfer again.
    forbidden = client.post(
        f"/user-groups/{created['id']}/transfer-ownership", json={"new_owner_id": "user-a"}, headers=_bearer_for("user-a")
    )
    assert forbidden.status_code == 400

    forced = client.post(
        f"/user-groups/{created['id']}/transfer-ownership",
        json={"new_owner_id": "user-a"},
        headers=_bearer_for("admin-1", role="admin"),
    )
    assert forced.status_code == 200
    assert forced.json()["owner_id"] == "user-a"


# --- Onboarding requests -----------------------------------------------------


def test_onboarding_request_full_approve_flow(client):
    group = client.post("/user-groups", json={"name": "Team"}, headers=_bearer_for("owner-1")).json()

    created = client.post(
        "/onboarding-requests",
        json={"target_email": "newperson@example.com", "target_user_group_id": group["id"]},
        headers=_bearer_for("owner-1"),
    )
    assert created.status_code == 201
    request_id = created.json()["id"]

    pending = client.get("/onboarding-requests", headers=_bearer_for("admin-1", role="admin"))
    assert request_id in [r["id"] for r in pending.json()]

    group_requests = client.get(f"/user-groups/{group['id']}/onboarding-requests", headers=_bearer_for("owner-1"))
    assert request_id in [r["id"] for r in group_requests.json()]

    approved = client.post(
        f"/onboarding-requests/{request_id}/approve",
        json={"password": "correct-horse-battery"},
        headers=_bearer_for("admin-1", role="admin"),
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "APPROVED"

    login = client.post("/auth/login", json={"email": "newperson@example.com", "password": "correct-horse-battery"})
    assert login.status_code == 200

    detail = client.get(f"/user-groups/{group['id']}", headers=_bearer_for("owner-1")).json()
    assert "newperson@example.com" in [m["email"] for m in detail["members"]]


def test_onboarding_request_reject_flow(client):
    group = client.post("/user-groups", json={"name": "Team"}, headers=_bearer_for("owner-1")).json()
    created = client.post(
        "/onboarding-requests",
        json={"target_email": "newperson@example.com", "target_user_group_id": group["id"]},
        headers=_bearer_for("owner-1"),
    ).json()

    rejected = client.post(
        f"/onboarding-requests/{created['id']}/reject",
        json={"decision_notes": "not needed"},
        headers=_bearer_for("admin-1", role="admin"),
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "REJECTED"

    login = client.post("/auth/login", json={"email": "newperson@example.com", "password": "whatever123"})
    assert login.status_code == 401


def test_onboarding_request_requires_ownership_of_target_group(client):
    other_group = client.post("/user-groups", json={"name": "Not mine"}, headers=_bearer_for("owner-2")).json()

    response = client.post(
        "/onboarding-requests",
        json={"target_email": "x@example.com", "target_user_group_id": other_group["id"]},
        headers=_bearer_for("owner-1"),
    )
    assert response.status_code == 400


# --- Document groups ---------------------------------------------------------


def test_create_document_group_allows_any_real_user_and_makes_them_owner(client):
    created = client.post("/document-groups", json={"name": "Docs"}, headers=_bearer_for("user-a"))
    assert created.status_code == 201
    assert created.json()["content_version"] == 0
    assert created.json()["owner_id"] == "user-a"

    by_admin = client.post("/document-groups", json={"name": "Admin docs"}, headers=_bearer_for("admin-1", role="admin"))
    assert by_admin.status_code == 201
    assert by_admin.json()["owner_id"] == "admin-1"


def test_create_document_group_rejects_anonymous_and_service_callers(monkeypatch):
    import app.auth as auth_module

    reset_app_db()
    configured = dataclasses.replace(api.settings, api_key="secret-key", api_rate_limit_per_minute=0)
    monkeypatch.setattr(api, "settings", configured)
    monkeypatch.setattr(auth_module, "settings", configured)
    client = TestClient(api.app)

    anonymous = client.post("/document-groups", json={"name": "Docs"})
    assert anonymous.status_code == 401  # no bearer/API key at all -> auth failure, not the ownership check

    service = client.post("/document-groups", json={"name": "Docs"}, headers={"X-API-Key": "secret-key"})
    assert service.status_code == 403


def test_list_document_groups_includes_owned_groups_even_without_a_grant(client):
    admin_headers = _bearer_for("admin-1", role="admin")
    owned = client.post("/document-groups", json={"name": "Mine"}, headers=_bearer_for("user-a")).json()
    client.post("/document-groups", json={"name": "Unrelated"}, headers=admin_headers)

    # user-a owns "Mine" but has granted no User Group access to it yet -
    # it must still show up so the owner can manage it.
    user_view = client.get("/document-groups", headers=_bearer_for("user-a"))
    assert [g["id"] for g in user_view.json()] == [owned["id"]]


def test_get_document_group_allowed_for_owner_without_a_grant(client):
    owned = client.post("/document-groups", json={"name": "Mine"}, headers=_bearer_for("user-a")).json()

    response = client.get(f"/document-groups/{owned['id']}", headers=_bearer_for("user-a"))
    assert response.status_code == 200

    stranger = client.get(f"/document-groups/{owned['id']}", headers=_bearer_for("user-b"))
    assert stranger.status_code == 403


def test_document_group_management_is_owner_or_admin_only(client):
    admin_headers = _bearer_for("admin-1", role="admin")
    owned = client.post("/document-groups", json={"name": "Mine"}, headers=_bearer_for("user-a")).json()
    user_group = client.post("/user-groups", json={"name": "UG"}, headers=_bearer_for("user-b")).json()
    
    # Grant user-b's group access so user-b can reach the doc group (but
    # doesn't own it) - reachability alone must not grant management.
    client.post(
        f"/document-groups/{owned['id']}/associations",
        json={"user_group_id": user_group["id"]},
        headers=_bearer_for("user-a"),
    )

    for headers, expected in [(_bearer_for("user-b"), 403), (_bearer_for("user-a"), 200), (admin_headers, 200)]:
        response = client.patch(f"/document-groups/{owned['id']}", json={"description": "updated"}, headers=headers)
        assert response.status_code == expected

    forbidden_associations = client.get(f"/document-groups/{owned['id']}/associations", headers=_bearer_for("user-b"))
    assert forbidden_associations.status_code == 403

    forbidden_deactivate = client.post(f"/document-groups/{owned['id']}/deactivate", headers=_bearer_for("user-b"))
    assert forbidden_deactivate.status_code == 403

    owner_deactivate = client.post(f"/document-groups/{owned['id']}/deactivate", headers=_bearer_for("user-a"))
    assert owner_deactivate.status_code == 200


def test_document_group_grant_and_revoke_by_owner(client):
    doc_group = client.post("/document-groups", json={"name": "Mine"}, headers=_bearer_for("user-a")).json()
    user_group = client.post("/user-groups", json={"name": "UG"}, headers=_bearer_for("user-a")).json()

    grant = client.post(
        f"/document-groups/{doc_group['id']}/associations",
        json={"user_group_id": user_group["id"]},
        headers=_bearer_for("user-a"),
    )
    assert grant.status_code == 201

    listed = client.get(f"/document-groups/{doc_group['id']}/associations", headers=_bearer_for("user-a"))
    assert len(listed.json()) == 1

    revoke = client.delete(
        f"/document-groups/{doc_group['id']}/associations/{user_group['id']}", headers=_bearer_for("user-a")
    )
    assert revoke.status_code == 204


def test_list_document_groups_scopes_non_admin_to_reachable(client):
    admin_headers = _bearer_for("admin-1", role="admin")
    reachable = client.post("/document-groups", json={"name": "Reachable"}, headers=admin_headers).json()
    client.post("/document-groups", json={"name": "Unreachable"}, headers=admin_headers)

    user_group = client.post("/user-groups", json={"name": "UG"}, headers=_bearer_for("user-a")).json()
    client.post(
        f"/document-groups/{reachable['id']}/associations",
        json={"user_group_id": user_group["id"]},
        headers=admin_headers,
    )

    admin_view = client.get("/document-groups", headers=admin_headers)
    user_view = client.get("/document-groups", headers=_bearer_for("user-a"))

    assert {g["name"] for g in admin_view.json()} == {"Reachable", "Unreachable"}
    assert {g["name"] for g in user_view.json()} == {"Reachable"}


def test_get_document_group_forbidden_when_unreachable(client):
    admin_headers = _bearer_for("admin-1", role="admin")
    group = client.post("/document-groups", json={"name": "Docs"}, headers=admin_headers).json()

    response = client.get(f"/document-groups/{group['id']}", headers=_bearer_for("user-a"))
    assert response.status_code == 403

    admin_response = client.get(f"/document-groups/{group['id']}", headers=admin_headers)
    assert admin_response.status_code == 200


def test_document_group_deactivate_reactivate_and_associations_lifecycle(client):
    admin_headers = _bearer_for("admin-1", role="admin")
    doc_group = client.post("/document-groups", json={"name": "Docs"}, headers=admin_headers).json()
    user_group = client.post("/user-groups", json={"name": "UG"}, headers=_bearer_for("user-a")).json()

    grant = client.post(
        f"/document-groups/{doc_group['id']}/associations",
        json={"user_group_id": user_group["id"]},
        headers=admin_headers,
    )
    assert grant.status_code == 201

    listed = client.get(f"/document-groups/{doc_group['id']}/associations", headers=admin_headers)
    assert len(listed.json()) == 1

    revoke = client.delete(
        f"/document-groups/{doc_group['id']}/associations/{user_group['id']}", headers=admin_headers
    )
    assert revoke.status_code == 204
    assert client.get(f"/document-groups/{doc_group['id']}/associations", headers=admin_headers).json() == []

    deactivated = client.post(f"/document-groups/{doc_group['id']}/deactivate", headers=admin_headers)
    assert deactivated.status_code == 200
    assert deactivated.json()["is_deactivated"] is True

    reactivated = client.post(f"/document-groups/{doc_group['id']}/reactivate", headers=admin_headers)
    assert reactivated.status_code == 200
    assert reactivated.json()["is_deactivated"] is False
